"""Report-125 CPU comparison with report-111 freeze; reuse VQ byte evidence."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np

from compression.daspack_float32 import decode, encode
from finetuning.feasibility_metrics import target_supported_spectra
from finetuning.fit_lifting_allocation import transport
from finetuning.run_feasibility_context_alignment import safe_train_row, select_training_rows
from finetuning.run_feasibility_full_coverage import coverage_guards
from finetuning.run_feasibility_fit_routing import identity, verify, write_json
from finetuning.streaming_physical_summary import StreamingPhysicalSummary


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"results/experiments/feasibility_context_alignment_20261118"
MATURE = BASE/"mature/mature/endpoint"
OUT = ROOT/"results/experiments/febus_daspack_benchmark_20261123"
REPORT = ROOT/"progress_reports/125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md"
COMMIT = "ec268cd5abdfb52511d6e9eadc8188871e817200"
GRID = (.125, .25, .5, 1., 2., 4., 8., 16., 32., 64.)


def read(path):
    return json.loads(path.read_text())


def paths_and_rows():
    p = read(BASE/"mature/scientific_protocol.json")
    paths = {k: ROOT/r["path"] for k, r in p["inputs"].items()}
    for key, path in paths.items():
        if identity(path)["sha256"] != p["inputs"][key]["sha256"]:
            raise ValueError(f"Report-111 input changed: {key}")
    verify(ROOT/p["mature"]["path"], {"bytes": (ROOT/p["mature"]["path"]).stat().st_size,
                                      "sha256": p["mature"]["sha256"]})
    with paths["manifest"].open(newline="") as f:
        manifest = list(csv.DictReader(f))
    hist = read(paths["checks"])
    indexed = {r["sample_path"]: r for r in manifest}
    check = [{**indexed[r["sample_path"]], **r} for r in hist["checks"]]
    fit = {}
    for row in select_training_rows(manifest, read(paths["metadata"]), read(paths["clock_exclusions"])):
        fit.setdefault(row["drive_id"], row)
    if set(fit) & {r["drive_id"] for r in check} or len(fit) != 30 or len(check) != 136:
        raise ValueError("Incorrect subset")
    for row in check:
        safe_train_row(row)
        if identity(ROOT/row["sample_path"])["sha256"] != hist["input_sha256"][row["sample_path"]]:
            raise ValueError("Historical waveform hash mismatch")
    maps = {r["channel_map_id"]: r for r in map(json.loads, paths["channel_maps"].read_text().splitlines())}
    return list(fit.values()), check, maps, read(paths["reference_scales"])["scales"]


def historical(check, maps):
    r = read(MATURE/"results.json")
    decision = read(BASE/"decision.json")
    endpoint_identity = identity(MATURE/"results.json")
    if endpoint_identity["sha256"] not in decision["evaluations_sha256"].values():
        raise ValueError("Report-111 endpoint is not hash-bound")
    if len(r["tiles"]) != len(check) or r["heldout_claim"]:
        raise ValueError("Wrong report-111 endpoint")
    frame_bytes = 0
    for i, (row, tile) in enumerate(zip(check, r["tiles"])):
        if row["sample_path"] != tile["sample_path"] or not tile["decode_replay_bit_exact"]:
            raise ValueError("Unpaired VQ tile")
        verify(MATURE/f"{i:03d}.fpb", {"sha256": tile["sha256"], "bytes": tile["bundle_bytes"]})
        frame_bytes += tile["bundle_bytes"]
    geo = transport(check, maps)
    if geo != (MATURE/"transport.zlib").read_bytes():
        raise ValueError("Geometry differs")
    contract = read(MATURE/"decoder_contract.json")
    if (identity(MATURE/"receiver.pt")["sha256"] != contract["model_sha256"]
            or identity(MATURE/"registry.zlib")["sha256"] != contract["registry_sha256"]):
        raise ValueError("Frozen delivery changed")
    if (frame_bytes + len(geo) != r["rate"]["shared_model"]["bytes"]
            or round(r["stream_bpc"], 5) != .69969 or round(r["macro_families"], 5) != .49034):
        raise ValueError("Historical point did not reproduce")
    return r, geo, endpoint_identity


def tile(row):
    path = ROOT/row["sample_path"]
    with np.load(path, allow_pickle=False) as npz:
        raw = npz["data"]
    if raw.dtype != np.float32 or raw.shape != (int(row["channels"]), 1000):
        raise ValueError("Incorrect prepared tile shape/dtype")
    return raw


def evaluate(raw, step, coder, uniform):
    start = time.perf_counter()
    frame, actual_step, n, side = encode(raw, step, coder, uniform)
    enc = time.perf_counter() - start
    start = time.perf_counter()
    restored = decode(frame, coder)
    dec = time.perf_counter() - start
    exact = (~np.isfinite(raw) | ((raw == 0) & np.signbit(raw)))
    finite = np.isfinite(raw)
    if (raw.shape != restored.shape or not np.isfinite(restored[finite]).all()
            or not np.array_equal(raw.view("u4")[exact], restored.view("u4")[exact])):
        raise ValueError("Float32 integrity failure")
    maximum = float(np.max(np.abs(restored[finite].astype(float) - raw[finite].astype(float)), initial=0.))
    if maximum > actual_step / 2:
        raise ValueError(f"Actual error {maximum:g} exceeds {actual_step/2:g}")
    return frame, restored, dict(step=actual_step, max_abs_error=maximum, frame_bytes=len(frame),
                                 payload_bytes=n, exact_side_bytes=side, encode_s=enc, decode_s=dec)


def synth(wheel, coder, uniform):
    # Use all widths in the check manifest, plus explicit weak and extreme lanes.
    _, check, _, _ = paths_and_rows()
    rng = np.random.default_rng(125)
    widths = sorted({1, 2, 3, 5, 512, *(int(r["channels"]) for r in check)})
    records = []
    for w in widths:
        for kind in ("mixed", "constant"):
            x = rng.normal(size=(w, 1000)).astype("f4") if kind == "mixed" else np.zeros((w, 1000), "f4")
            if kind == "mixed":
                x[0, :8].view("u4")[:] = [1, 0x80000000, 0x7fc01234, 0xff800000,
                                          0x7f800000, 0x7f7fffff, 0, 0x80000001]
            for step in (.125, 8.):
                frame, restored, r = evaluate(x, step, coder, uniform)
                if not np.array_equal(restored.view("u4"), decode(frame, coder).view("u4")):
                    raise ValueError("Synthetic replay mismatch")
                records.append(dict(width=w, kind=kind, **r))
    return records


def choose(probe, target):
    below = [r for r in probe if r["bpc"] <= target]
    above = [r for r in probe if r["bpc"] > target]
    closest = lambda seq: sorted(seq, key=lambda r: (abs(r["bpc"] - target), r["ratio"]))
    # At most two points either side; if one side is absent, still expose the
    # closest measured points, not projected or hand-picked settings.
    return sorted({r["ratio"] for r in closest(below)[:2]+closest(above)[:2]})


def main(stage, output, wheel):
    from daspack import DASCoder, Quantizer
    module = Path(importlib.import_module("daspack.compute").__file__)
    with zipfile.ZipFile(wheel) as z:
        so, = [name for name in z.namelist() if name.startswith("daspack/") and name.endswith(".so")]
        if z.read(so) != module.read_bytes():
            raise ValueError("Installed library differs from delivered wheel")
    coder = DASCoder(threads=1)
    uniform = Quantizer.Uniform
    if stage == "freeze":
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(REPORT, output/"protocol.original.md")
    fit, check, maps, scales = paths_and_rows()
    vq, geo, vqid = historical(check, maps)
    files = {r["sample_path"]: identity(ROOT/r["sample_path"]) for r in fit+check}
    protocol = dict(wheel=identity(wheel), codec_commit=COMMIT, grid=GRID, vq=vqid,
                    source={str(p.relative_to(ROOT)): identity(p) for p in
                            (Path(__file__), ROOT/"compression/daspack_float32.py")},
                    report=identity(output/"protocol.original.md"), fit=fit, check=check, inputs=files,
                    precision="step=float32(2*ratio*100*P0[group]); native ties away; exact escapes",
                    platform="Python/NumPy/Torch and OS shared; DASPack wheel plus frame reader paid")
    if stage == "freeze":
        write_json(output/"protocol.json", protocol)
        write_json(output/"protocol.freeze.json", identity(output/"protocol.json"))
        write_json(output/"synthetic.json", synth(wheel, coder, uniform))
        fit_data = [tile(r) for r in fit]
        gbytes = len(transport(fit, maps))
        cells = sum(x.size for x in fit_data)
        probe = []
        for ratio in GRID:
            b = gbytes
            for row, raw in zip(fit, fit_data):
                b += len(evaluate(raw, 200 * ratio * scales[row["group_id"]], coder, uniform)[0])
            probe.append(dict(ratio=ratio, bytes=b, cells=cells, bpc=8*b/cells))
        selected = choose(probe, vq["stream_bpc"])
        write_json(output/"selection.json", dict(probe=probe, ratio=selected,
                                                  protocol=identity(output/"protocol.json")))
        write_json(output/"selection.freeze.json", identity(output/"selection.json"))
        return
    verify(output/"protocol.json", read(output/"protocol.freeze.json"))
    if json.loads(json.dumps(protocol)) != read(output/"protocol.json"):
        raise ValueError("Frozen protocol differs")
    verify(output/"selection.json", read(output/"selection.freeze.json"))
    selected = read(output/"selection.json")["ratio"]
    write_json(output/"started.json", {"selection": identity(output/"selection.json")})
    (output/"geometry.zlib").write_bytes(geo)
    shutil.copyfile(wheel, output/wheel.name)
    shutil.copyfile(ROOT/"compression/daspack_float32.py", output/"daspack_float32.py")
    install = wheel.stat().st_size + (output/"daspack_float32.py").stat().st_size
    decoded = []
    for ratio in selected:
        d = output/f"ratio_{ratio:g}"
        d.mkdir()
        summary, records = StreamingPhysicalSummary(scales, maps), []
        for i, row in enumerate(check):
            raw = tile(row)
            scale = scales[row["group_id"]]
            frame, restored, rec = evaluate(raw, 200 * ratio * scale, coder, uniform)
            path = d/f"{i:03d}.dpf"
            path.write_bytes(frame)
            persisted = decode(path.read_bytes(), coder)
            if not np.array_equal(persisted.view("u4"), restored.view("u4")):
                raise ValueError("Persisted DASPack replay differs")
            summary.update(row, raw, persisted, len(frame))
            records.append(dict(**rec, group_id=row["group_id"], sample_path=row["sample_path"],
                                sha256=identity(path)["sha256"],
                                spectral_statistics=target_supported_spectra(raw, persisted, float(row["dt_s"]), scale)))
        stats = summary.result(len(geo))
        stats["coverage_guards"] = coverage_guards(stats, records)
        stats["tiles"] = records
        stats["installed_bytes"] = install
        stats["self_contained_bytes"] = install + stats["stream_bytes"]
        i = identity(output/"selection.json")
        write_json(d/"results.json", stats)
        decoded.append(dict(ratio=ratio, bytes=stats["stream_bytes"], bpc=stats["stream_bpc"],
                            nrmse=stats["macro_families"], installed_bytes=install,
                            families=stats["families"], groups=stats["groups"],
                            result=identity(d/"results.json"), selection=i))
    write_json(output/"results.json", dict(vq=dict(rate=vq["rate"], nrmse=vq["macro_families"],
               groups=vq["groups"], families=vq["families"], identity=vqid), daspack=decoded,
               cells=vq["cells"], files=43, windows=136, test_read=False, updates=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("freeze", "evaluate"))
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    main(a.stage, a.output, a.wheel)
