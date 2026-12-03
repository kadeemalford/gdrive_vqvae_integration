"""Replicate frozen codec comparisons on report-123 velocity windows."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np
import torch

from compression import orcas_full_coverage as codec
from compression.daspack_float32 import decode
from finetuning import run_external_egs_routing as egs
from finetuning import run_external_forge_codec_transfer as forge
from finetuning import run_febus_daspack_benchmark as das
from finetuning import run_febus_orcas_benchmark as orcas
from finetuning.prospective_metrics import PhysicalAccumulator

identity, read, verify, write_json = das.identity, das.read, das.verify, das.write_json
OUT = das.ROOT/"results/experiments/external_egs_codec_transfer_20261124"
REPORT = das.ROOT/"progress_reports/131-EXTERNAL_EGS_ORCAS_DASPACK_REPLICATION.md"
INDEX = struct.Struct("<4sIIII")


def replay(path, frames, decode_frame):
    with path.open("xb") as file:
        file.write(INDEX.pack(b"EGC1", *(len(f) for f in frames)) + b"".join(frames))
    data = path.read_bytes()
    magic, *lengths = INDEX.unpack_from(data)
    if magic != b"EGC1" or sum(lengths)+INDEX.size != len(data):
        raise ValueError("Invalid EGC1 frame lengths")
    offset = INDEX.size
    decoded = []
    for size in lengths:
        decoded.append(decode_frame(data[offset:offset+size]))
        offset += size
    return np.concatenate(decoded, axis=1)


def summarize(raw, decoded, sigma):
    if decoded.shape != raw.shape:
        raise ValueError("Incomplete decoded geometry")
    records = []
    for x, y in zip(raw, decoded):
        stats = PhysicalAccumulator()
        for start in (0, 2000):
            stats.update(x[start:start+2000], y[start:start+2000])
        records.append(stats.result(sigma/100))
    error = [r["nrmse_star"] for r in records]
    return dict(nrmse=float(np.mean(error)), p90=float(np.quantile(error, .9)),
                sse=sum(r["sse"] for r in records), max_error=max(r["max_error"] for r in records),
                mean_abs_channel_bias=float(np.mean([abs(r["bias"]) for r in records])))


def comparisons(rows, field):
    points = {p: {r["session"]: r for r in rows if r["point"] == p} for p in {r["point"] for r in rows}}
    result = []
    for a, x in sorted(points.items()):
        for b, y in sorted(points.items()):
            if a.split("_")[0] != b.split("_")[0] and all(
                    x[k][field] <= y[k][field] and x[k]["nrmse"] < y[k]["nrmse"] for k in ("C", "D")):
                result.append([a, b])
    return result


def main(out):
    from daspack import DASCoder, Quantizer, compute

    torch.set_num_threads(1)
    source = egs.OUT/"plan.json"
    verify(source, read(egs.OUT/"plan.freeze.json"))
    plan = read(source)
    for name, record in plan["sources"].items():
        verify(das.ROOT/name, record)
    if (plan["starts"], plan["length"], plan["width"], plan["dataset"]) != ([57600, 576000], 2000, 268, "data_product/data"):
        raise ValueError("Unexpected frozen EGS coverage")
    prior = forge.OUT.with_name(forge.OUT.name+"_verified")/"protocol.json"
    verify(prior, read(prior.with_name("protocol.freeze.json")))
    frozen = read(prior)
    if frozen["ks"] != list(forge.KS) or frozen["ratios"] != list(forge.RATIOS):
        raise ValueError("Frozen points differ from FORGE")
    assets = orcas.OUT/"installation"
    for n, record in frozen["orcas"].items():
        verify(assets/n, record)
    verify(Path(codec.__file__), frozen["orcas"]["orcas_full_coverage.py"])
    wheel, = assets.glob("bitarray*.whl")
    with zipfile.ZipFile(wheel) as z:
        for n in ("_bitarray", "_util"):
            path = Path(importlib.util.find_spec("bitarray."+n).origin)
            if z.read("bitarray/"+path.name) != path.read_bytes():
                raise ValueError("Installed bitarray differs from archive")
    wheel, = das.OUT.glob("*.whl")
    verify(wheel, frozen["daspack"])
    with zipfile.ZipFile(wheel) as z:
        so, = [n for n in z.namelist() if n.startswith("daspack/") and n.endswith(".so")]
        if z.read(so) != Path(compute.__file__).read_bytes():
            raise ValueError("Installed DASPack differs from archive")
    verify(Path(decode.__code__.co_filename), identity(das.OUT/"daspack_float32.py"))
    model = codec.load_model(assets)
    charge = Path(__file__).stat().st_size
    installations = dict(orc1=charge+sum(r["bytes"] for r in frozen["orcas"].values()),
                         daspack=charge+wheel.stat().st_size+(das.OUT/"daspack_float32.py").stat().st_size)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    write_json(out/"protocol.json", dict(report=identity(out/"protocol.original.md"), plan=identity(source),
               forge=identity(prior), runner=identity(Path(__file__)), installations=installations))
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
    fit = [w for r in plan["rows"] if r["role"] == "fit" for w in egs.load(r)]
    sigma = egs.calibration(fit)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid fit scale")
    wave_hash = lambda w: hashlib.sha256(w["raw"].tobytes()).hexdigest()
    fingerprints = {w["sample_path"]: wave_hash(w) for w in fit}
    seen = set(fingerprints.values())
    if len(seen) != 4:
        raise ValueError("Unexpected fit cohort")
    write_json(out/"fit.json", dict(sigma=sigma, waveforms=fingerprints, protocol=identity(out/"protocol.json")))
    fit_id = identity(out/"fit.json")
    write_json(out/"fit.freeze.json", fit_id)
    coder, records = DASCoder(threads=1), []
    for source_row in (r for r in plan["rows"] if r["role"] == "check"):
        windows = egs.load(source_row)
        hashes = [wave_hash(w) for w in windows]
        if len(set(hashes)) != 2 or set(hashes)&seen:
            raise ValueError("Duplicate check waveform")
        seen.update(hashes)
        tiles = [np.ascontiguousarray(x.T) for w in windows for x in np.split(w["raw"], 2, axis=0)]
        raw = np.concatenate(tiles, axis=1)
        if not np.isfinite(raw).all() or np.any((raw == 0) & np.signbit(raw)):
            raise ValueError("ORC1 cannot represent special bit patterns")
        projections = [codec.project(x, model[0]) for x in tiles]
        sid = source_row["session"]
        folder = out/sid
        folder.mkdir()
        geometry = folder/"geometry.zlib"
        geometry.write_bytes(zlib.compress(json.dumps(dict(origin=source_row, starts=plan["starts"],
                            channels=list(range(268)), units="m/s", samples=plan["length"]),
                            sort_keys=True, separators=(",", ":")).encode(), 6))
        for method, grid in (("orc1", forge.KS), ("daspack", forge.RATIOS)):
            for k in grid:
                if method == "orc1":
                    frames = [orcas.wire(x, p, k, model)[0] for x, p in zip(tiles, projections)]
                    reader = lambda data: codec.decode(data, model)
                else:
                    delivered = [das.evaluate(x, 2*k*sigma, coder, Quantizer.Uniform) for x in tiles]
                    frames = [d[0] for d in delivered]
                    reader = lambda data: decode(data, coder)
                name = f"{method}_{k}"
                path = folder/f"{name}.bin"
                restored = replay(path, frames, reader)
                if method == "daspack":
                    np.testing.assert_array_equal(restored.view("u4"), np.concatenate(
                        [d[1] for d in delivered], axis=1).view("u4"))
                stats = summarize(raw, restored, sigma)
                size = path.stat().st_size+geometry.stat().st_size
                records.append(dict(session=sid, point=name, bpc=8*size/raw.size, waveforms=hashes, cells=raw.size,
                                    stream_bytes=size, installed_bytes=size+installations[method],
                                    file=identity(path), geometry=identity(geometry), **stats))
    write_json(out/"results.json", dict(rows=records, fit=fit_id, updates=0, febus_waveforms_read=0,
               stream_dominance=comparisons(records, "stream_bytes"),
               installed_dominance=comparisons(records, "installed_bytes")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
