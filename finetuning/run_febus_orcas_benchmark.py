"""CPU, fit-only selection and frozen ORC1 replay on the report-111 panel."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import bitarray
import numpy as np
import torch

from compression import orcas_full_coverage as codec
from finetuning import run_febus_daspack_benchmark as shared


ROOT = shared.ROOT
OUT = ROOT/"results/experiments/febus_orcas_benchmark_20261124"
REPORT = ROOT/"progress_reports/126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md"
COMMIT = "7722625ea40b2ece4c696a30ddf7a6dc987627c2"
GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256, 584, 635, 1024)
identity, verify, read, write_json = shared.identity, shared.verify, shared.read, shared.write_json


def wire(raw, projection, k, model):
    scales, values = projection
    support, symbols, selected = codec.quantize(values, k, model[2])
    frame, accounting = codec.encode(raw.shape, scales, support, symbols)
    if sum(accounting.values()) != len(frame):
        raise ValueError("Unaccounted ORC1 bytes")
    _, levels, _ = model
    return frame, dict(**accounting, coefficients=len(selected),
                       above_levels=int((selected > levels[-1]).sum()),
                       below_levels=int((selected < levels[0]).sum()))


def preflight(model, upstream, check):
    spec = importlib.util.spec_from_file_location("published_partition", upstream/"src/partition.py")
    partition = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(partition)
    rng = np.random.default_rng(126)
    shapes = {(int(r["channels"]), 1000) for r in check}
    shapes |= {(1, 1), (2, 65), (15, 63), (16, 64), (17, 65), (1, 1025)}
    records = []
    for shape in sorted(shapes):
        c, t = codec.padded_shape(*shape)
        probe = np.arange(1, 1+np.prod(shape)).reshape(shape)
        padded = np.zeros((t, c), dtype=probe.dtype)
        padded[:shape[1], :shape[0]] = probe.T
        patches = codec.pack_patches(probe)
        np.testing.assert_array_equal(patches, partition.reshape2patches(padded))
        np.testing.assert_array_equal(codec.unpack_patches(patches, *shape), probe)
        if np.count_nonzero(patches) != probe.size:
            raise ValueError("Incorrect padding coverage")
        mixed = rng.standard_normal(shape, dtype=np.float32)
        mixed[-1, :] = 0
        mixed[0, -1] = 15
        for kind, raw in (("zero", np.zeros(shape, "f4")), ("mixed", mixed)):
            scales, values = codec.project(raw, model[0])
            np.testing.assert_array_equal(scales, np.max(np.abs(raw), axis=1))
            for k in (1, 635, 1024):
                support, symbols, _ = codec.quantize(values, k, model[2])
                frame, accounting = wire(raw, (scales, values), k, model)
                got_shape, got_scales, got_support, got_symbols = codec.parse(frame)
                assert got_shape == shape
                np.testing.assert_array_equal(got_scales.view("u4"), scales.view("u4"))
                np.testing.assert_array_equal(got_support, support)
                np.testing.assert_array_equal(got_symbols, symbols)
                direct = codec.reconstruct(shape, scales, support, symbols, model)
                replay = codec.decode(frame, model)
                np.testing.assert_array_equal(direct.view("u4"), replay.view("u4"))
                assert replay.shape == shape and np.isfinite(replay).all()
                if kind == "zero":
                    assert np.count_nonzero(replay) == 0
                records.append(dict(shape=shape, padded=[c, t], kind=kind, k=k,
                                    frame_bytes=len(frame), **accounting))
    mask = np.ones((1, 1024), dtype=bool)
    q = np.full(1024, 19, "u1")
    frame, _ = codec.encode((16, 64), np.ones(16, "f4"), mask, q)
    np.testing.assert_array_equal(codec.parse(frame)[-1], q)
    corrupt = frame[:24] + bytes([frame[24] ^ 1]) + frame[25:]
    for method, args in ((codec.parse, (corrupt,)), (codec.project, (np.full((1, 1), np.nan, "f4"), model[0]))):
        try:
            method(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid synthetic input was accepted")
    return records


def select(probe, target):
    picked = {}
    for metric, value in target.items():
        for op, side in ((lambda x: x <= value, "at_or_below"), (lambda x: x > value, "above")):
            point = min((p for p in probe if op(p[metric])),
                        key=lambda p: (abs(p[metric]-value), p["k"]), default=None)
            picked[f"{metric}_{side}"] = point["k"] if point else None
    return picked, sorted({k for k in picked.values() if k is not None})


def main(stage, out, upstream, wheel):
    torch.set_num_threads(1)
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT or subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "-uno"]):
        raise ValueError("Wrong/modified ORCAS checkout")
    module = Path(importlib.util.find_spec("bitarray._bitarray").origin)
    util = Path(importlib.util.find_spec("bitarray._util").origin)
    with zipfile.ZipFile(wheel) as z:
        if any(z.read("bitarray/"+p.name) != p.read_bytes() for p in (module, util)):
            raise ValueError("Installed bitarray differs from wheel")
    fit, check, maps, scales = shared.paths_and_rows()
    vq, geo, vqid = shared.historical(check, maps)
    prior_path = shared.OUT/"protocol.json"
    verify(prior_path, read(shared.OUT/"protocol.freeze.json"))
    prior = read(prior_path)
    if fit != prior["fit"] or check != prior["check"]:
        raise ValueError("Panel membership changed from report 125")
    for path, expected in prior["inputs"].items():
        verify(ROOT/path, expected)
    model = codec.load_model(upstream/"models")
    if stage == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(REPORT, out/"protocol.original.md")
    protocol = dict(upstream=COMMIT, models={n: identity(upstream/"models"/n) for n in codec.ASSETS},
                    wheel=identity(wheel), grid=list(GRID), vq=vqid, cohort=identity(prior_path),
                    source={str(p.relative_to(ROOT)): identity(p) for p in
                            map(Path, (codec.__file__, __file__, shared.__file__))},
                    libraries=dict(numpy=np.__version__, torch=str(torch.__version__), bitarray=bitarray.__version__),
                    report=identity(out/"protocol.original.md"))
    if stage == "freeze":
        write_json(out/"protocol.json", protocol)
        write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
        write_json(out/"synthetic.json", preflight(model, upstream, check))
        fit_data = [(r, raw, codec.project(raw, model[0])) for r in fit for raw in (shared.tile(r),)]
        fit_geo = len(shared.transport(fit, maps))
        probe = []
        for k in GRID:
            records = shared.StreamingPhysicalSummary(scales, maps)
            for row, raw, projection in fit_data:
                frame, _ = wire(raw, projection, k, model)
                records.update(row, raw, codec.decode(frame, model), len(frame))
            stats = records.result(fit_geo)
            probe.append(dict(k=k, bpc=stats["stream_bpc"], nrmse=stats["macro_families"],
                              cells=stats["cells"], bytes=stats["stream_bytes"], families=stats["families"]))
        target = dict(bpc=vq["stream_bpc"], nrmse=vq["macro_families"])
        names, ks = select(probe, target)
        write_json(out/"selection.json", dict(probe=probe, selected=names, ks=ks, target=target,
                                              protocol=identity(out/"protocol.json"),
                                              preflight=identity(out/"synthetic.json")))
        write_json(out/"selection.freeze.json", identity(out/"selection.json"))
        return
    verify(out/"protocol.json", read(out/"protocol.freeze.json"))
    if protocol != read(out/"protocol.json"):
        raise ValueError("Protocol changed after freeze")
    verify(out/"selection.json", read(out/"selection.freeze.json"))
    selected = read(out/"selection.json")
    verify(out/"protocol.json", selected["protocol"])
    verify(out/"synthetic.json", selected["preflight"])
    started = identity(out/"selection.json")
    write_json(out/"started.json", dict(selection=started))
    (out/"geometry.zlib").write_bytes(geo)
    installation = out/"installation"
    installation.mkdir()
    paths = [wheel, Path(codec.__file__), *(upstream/"models"/name for name in codec.ASSETS)]
    for path in paths:
        shutil.copyfile(path, installation/path.name)
    components = {p.name: identity(installation/p.name) for p in paths}
    size = sum(c["bytes"] for c in components.values())
    model = codec.load_model(installation)
    check_data = [(row, raw, codec.project(raw, model[0])) for row in check for raw in (shared.tile(row),)]
    points = []
    for k in selected["ks"]:
        folder = out/f"k_{k}"
        folder.mkdir()
        accum, records = shared.StreamingPhysicalSummary(scales, maps), []
        for i, (row, raw, projection) in enumerate(check_data):
            frame, accounting = wire(raw, projection, k, model)
            file = folder/f"{i:03d}.orc"
            file.write_bytes(frame)
            restored = codec.decode(file.read_bytes(), model)
            if not np.isfinite(restored).all():
                raise ValueError("Nonfinite ORC1 waveform")
            accum.update(row, raw, restored, len(frame))
            records.append(dict(**accounting, frame_bytes=len(frame), sha256=identity(file)["sha256"],
                                sample_path=row["sample_path"], group_id=row["group_id"],
                                spectral_statistics=shared.target_supported_spectra(
                                    raw, restored, float(row["dt_s"]), scales[row["group_id"]])))
        stats = accum.result(len(geo))
        stats["coverage_guards"] = shared.coverage_guards(stats, records)
        stats.update(tiles=records, installed_bytes=size, self_contained_bytes=size+stats["stream_bytes"])
        write_json(folder/"results.json", stats)
        points.append(dict(k=k, bpc=stats["stream_bpc"], nrmse=stats["macro_families"],
                           bytes=stats["stream_bytes"], families=stats["families"], groups=stats["groups"],
                           self_contained_bytes=stats["self_contained_bytes"], result=identity(folder/"results.json")))
    write_json(out/"results.json", dict(selection=started, vq=dict(rate=vq["rate"], nrmse=vq["macro_families"],
               families=vq["families"], groups=vq["groups"], identity=vqid),
               orcas=points, installation=components, cells=vq["cells"], files=43,
               windows=len(check), updates=0, test_read=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("freeze", "evaluate"))
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    main(a.stage, a.output, a.upstream, a.wheel)
