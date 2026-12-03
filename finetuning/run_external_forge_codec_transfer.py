"""Compare report-125/126 codec settings on frozen public FORGE clips."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import struct
import zipfile

import numpy as np
import torch

from compression import orcas_full_coverage as codec
from compression.daspack_float32 import decode
from finetuning import run_external_forge_routing as forge
from finetuning import run_febus_daspack_benchmark as das
from finetuning import run_febus_orcas_benchmark as orcas
from finetuning.prospective_metrics import PhysicalAccumulator

identity, verify, read, write_json = das.identity, das.verify, das.read, das.write_json
OUT = das.ROOT/"results/experiments/external_forge_codec_transfer_20261124"
REPORT = das.ROOT/"progress_reports/130-EXTERNAL_FORGE_ORCAS_DASPACK_TRANSFER.md"
KS, RATIOS = (32, 64, 128, 256), (1, 2, 32, 64)
INDEX = struct.Struct("<4sIII")


def metrics(x, y, scale):
    metrics = []
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("Invalid decoded event")
    for a, b in zip(x, y):
        accu = PhysicalAccumulator()
        accu.update(a.astype("f8")*11600, b.astype("f8")*11600)
        metrics.append(accu.result(scale*11600/100))
    errors = [p["nrmse_star"] for p in metrics]
    return dict(nrmse=float(np.mean(errors)), p90=float(np.quantile(errors, .9)),
                sse=sum(p["sse"] for p in metrics), max_error=max(p["max_error"] for p in metrics),
                mean_abs_channel_bias=float(np.mean([abs(p["bias"]) for p in metrics])))


def persist(path, frames, decode_frame):
    header = INDEX.pack(b"FGC1", *(len(frame) for frame in frames))
    with path.open("xb") as f:
        f.write(header + b"".join(frames))
    blob = path.read_bytes()
    tag, *lengths = INDEX.unpack_from(blob)
    if tag != b"FGC1" or sum(lengths)+INDEX.size != len(blob):
        raise ValueError("Bad event framing")
    pos, decoded = INDEX.size, []
    for n in lengths:
        decoded.append(decode_frame(blob[pos:pos+n]))
        pos += n
    return np.concatenate(decoded, axis=1)


def dominate(rows, cost):
    names = sorted({r["point"] for r in rows})
    panels = {n: sorted((r["stage"], r["well"], r[cost], r["nrmse"])
                        for r in rows if r["point"] == n) for n in names}
    result = []
    for a in names:
        for b in names:
            if a.split("_")[0] == b.split("_")[0]:
                continue
            pairs = list(zip(panels[a], panels[b], strict=True))
            if len(pairs) != 4 or any(x[:2] != y[:2] for x, y in pairs):
                raise ValueError("Unpaired event")
            if all(x[2] <= y[2] and x[3] < y[3] for x, y in pairs):
                result.append([a, b])
    return result


def main(out):
    from daspack import DASCoder, Quantizer, compute

    torch.set_num_threads(1)
    plan = forge.OUT/"plan.json"
    verify(plan, read(forge.OUT/"plan.freeze.json"))
    previous = read(plan)
    verify(Path(forge.__file__), previous["sources"][forge.SOURCE])
    if (previous["first_trace_zero_based"], previous["traces"], previous["samples"]) != (500, 256, 3000):
        raise ValueError("Unexpected FORGE geometry")
    rows = previous["rows"]
    selection = orcas.OUT/"selection.json"
    verify(selection, read(orcas.OUT/"selection.freeze.json"))
    if tuple(read(selection)["ks"]) != KS:
        raise ValueError("Unexpected ORCAS points")
    original = read(orcas.OUT/"results.json")
    verify(orcas.OUT/"results.json", read(orcas.OUT/"completion_audit.json")["results"])
    assets = orcas.OUT/"installation"
    for name, item in original["installation"].items():
        verify(assets/name, item)
    bitarray_wheel, = assets.glob("bitarray*.whl")
    with zipfile.ZipFile(bitarray_wheel) as z:
        for name in ("_bitarray", "_util"):
            installed = Path(importlib.util.find_spec("bitarray."+name).origin)
            if z.read("bitarray/"+installed.name) != installed.read_bytes():
                raise ValueError("Installed bitarray differs from archive")
    verify(Path(codec.__file__), original["installation"]["orcas_full_coverage.py"])
    verify(das.OUT/"protocol.json", read(das.OUT/"protocol.freeze.json"))
    prior_selections = (das.OUT, das.OUT/"fidelity_secondary")
    for p in prior_selections:
        verify(p/"selection.json", read(p/"selection.freeze.json"))
    if set(RATIOS) != {x for p in prior_selections for x in read(p/"selection.json")["ratio"]}:
        raise ValueError("DASPack points differ from report 125")
    wheel, = das.OUT.glob("*.whl")
    verify(wheel, read(das.OUT/"protocol.json")["wheel"])
    with zipfile.ZipFile(wheel) as z:
        so, = [n for n in z.namelist() if n.startswith("daspack/") and n.endswith(".so")]
        if z.read(so) != Path(compute.__file__).read_bytes():
            raise ValueError("Installed DASPack differs from archive")
    verify(Path(decode.__code__.co_filename), identity(das.OUT/"daspack_float32.py"))
    model = codec.load_model(assets)
    implementation = Path(__file__)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    # The small common index reader is shipped in this source file; charge it
    # to each installation equally, over the already charged codec readers.
    common = implementation.stat().st_size
    installations = {"orc1": common+sum(x["bytes"] for x in original["installation"].values()),
                     "daspack": common+wheel.stat().st_size+(das.OUT/"daspack_float32.py").stat().st_size}
    write_json(out/"protocol.json", dict(
        report=identity(out/"protocol.original.md"), plan=identity(plan), selection=identity(selection),
        runner=identity(implementation), daspack=identity(wheel), installations=installations,
        orcas=original["installation"], ks=KS, ratios=RATIOS))
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
    fit = [forge.load(r) for r in rows if r["role"] == "fit"]
    scales = {well: forge.calibration([w for w in fit if w["group_id"] == well]) for well in forge.WELLS}
    wave_hash = lambda x: hashlib.sha256(x["raw"].tobytes()).hexdigest()
    fit_hashes = {w["sample_path"]: wave_hash(w) for w in fit}
    write_json(out/"fit.json", dict(scales=scales, waveforms=fit_hashes, protocol=identity(out/"protocol.json")))
    fit_identity = identity(out/"fit.json")
    write_json(out/"fit.freeze.json", fit_identity)
    seen = set(fit_hashes.values())
    if len(seen) != len(fit):
        raise ValueError("Duplicated fit data")
    coder, output = DASCoder(threads=1), []
    for row in (r for r in rows if r["role"] == "check"):
        event = forge.load(row)
        if event["raw"].shape != (forge.NS, forge.WIDTH):
            raise ValueError("Unexpected time-by-channel FORGE array")
        raw, sha = np.ascontiguousarray(event["raw"].T), wave_hash(event)
        if sha in seen or not np.isfinite(raw).all() or np.any((raw == 0) & np.signbit(raw)):
            raise ValueError("Duplicate or special values in ORC1 event")
        seen.add(sha)
        tiles = np.split(raw, 3, axis=1)
        projections = [codec.project(a, model[0]) for a in tiles]
        folder = out/f"{row['stage']}_{row['well']}"
        folder.mkdir()
        geom = folder/"geometry.zlib"
        geom.write_bytes(event["geometry"])
        sigma = scales[row["well"]]
        for method, grid in (("orc1", KS), ("daspack", RATIOS)):
            for point in grid:
                if method == "orc1":
                    parts = [orcas.wire(x, p, point, model) for x, p in zip(tiles, projections)]
                    frames = [part[0] for part in parts]
                    reader = lambda frame: codec.decode(frame, model)
                else:
                    parts = [das.evaluate(x, 2*point*sigma, coder, Quantizer.Uniform) for x in tiles]
                    frames = [part[0] for part in parts]
                    reader = lambda frame: decode(frame, coder)
                name = f"{method}_{point}"
                path = folder/f"{name}.bin"
                y = persist(path, frames, reader)
                if method == "daspack":
                    np.testing.assert_array_equal(y.view("u4"), np.concatenate(
                        [part[1] for part in parts], axis=1).view("u4"))
                file = identity(path)
                size = file["bytes"]+geom.stat().st_size
                output.append(dict(stage=row["stage"], well=row["well"], waveform=sha, point=name,
                                   file=file, geometry=identity(geom), stream_bytes=size,
                                   bpc=8*size/raw.size, cells=raw.size,
                                   installed_bytes=size+installations[method], **metrics(raw, y, sigma)))
    write_json(out/"results.json", dict(fit=fit_identity, rows=output,
               stream_dominance=dominate(output, "stream_bytes"),
               installed_dominance=dominate(output, "installed_bytes"), febus_waveforms_read=0, updates=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
