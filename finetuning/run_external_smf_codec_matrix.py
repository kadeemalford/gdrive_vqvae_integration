"""Frozen fold0, ORCAS and DASPack on report-79's small external SMF panel."""
from collections import defaultdict
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import torch

from compression import orcas_full_coverage as orc
from compression.full_tile_vq_stream import FullTileVQWire
from finetuning import run_febus_daspack_benchmark as das, run_febus_orcas_benchmark as orcas
from finetuning.model_factory import build_model
from finetuning.prospective_metrics import PhysicalAccumulator
from finetuning.run_feasibility_full_coverage import encode_coverage, decode_coverage

identity, read, verify, write_json = das.identity, das.read, das.verify, das.write_json
BASE = das.ROOT/"results/experiments"
INPUT = BASE/"external_smf_stress_samples_v2_20261102"
OUT = BASE/"external_smf_frozen_vq_codec_matrix_20261125"
REPORT = das.ROOT/"progress_reports/136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md"
HEADER = struct.Struct("<4sIII")


def wrap(raw, encode):
    special = ~np.isfinite(raw) | ((raw == 0) & np.signbit(raw))
    positions = np.flatnonzero(special).astype("<u4")
    words = raw.view("u4").ravel()[positions]
    side = zlib.compress(np.column_stack((positions, words)).astype("<u4").tobytes(), 6) if len(positions) else b""
    frame = encode(np.where(special, np.float32(0), raw))
    body = HEADER.pack(b"SMX1", len(frame), len(side), len(positions)) + frame + side
    return body + struct.pack("<I", zlib.crc32(body)), len(side)


def unwrap(frame, decode):
    tag, length, side, count = HEADER.unpack_from(frame)
    end = HEADER.size+length
    if (tag != b"SMX1" or end+side+4 != len(frame) or bool(side) != bool(count)
            or zlib.crc32(frame[:-4]) != struct.unpack_from("<I", frame, len(frame)-4)[0]):
        raise ValueError("Invalid external SMF frame")
    y = np.ascontiguousarray(decode(frame[HEADER.size:end]))
    if count:
        info = np.frombuffer(zlib.decompress(frame[end:-4]), "<u4").reshape(-1, 2)
        positions, values = info.T
        if len(info) != count or positions[-1] >= y.size or np.any(positions[1:] <= positions[:-1]):
            raise ValueError("Invalid special side")
        y.view("u4").ravel()[positions] = values
    return y


def metrics(raw, y, scale):
    special = ~np.isfinite(raw) | ((raw == 0) & np.signbit(raw))
    if y.shape != raw.shape or y.dtype != raw.dtype:
        raise ValueError("Coverage differs")
    np.testing.assert_array_equal(y.view("u4")[special], raw.view("u4")[special])
    channel = []
    for x, z in zip(raw, y):
        good = np.isfinite(x)
        if good.any():
            accumulator = PhysicalAccumulator()
            accumulator.update(x[good], z[good])
            channel.append(accumulator.result(scale))
    norms = [r["nrmse_star"] for r in channel]
    return dict(nrmse=float(np.mean(norms)), p90=float(np.quantile(norms, .9)),
                sse=sum(x["sse"] for x in channel), max_error=max(x["max_error"] for x in channel),
                finite_cells=sum(x["cells"] for x in channel), special=int(special.sum()))


def main(out):
    from daspack import DASCoder, Quantizer, compute
    import importlib.util
    import zipfile

    torch.set_num_threads(4)
    if len(sys.argv) > 2:
        raise ValueError("Usage: module [new-output]")
    snapshot = das.MATURE.parent.parent/"code_snapshot"
    vendor_rel = Path("results/experiments/feasibility_context_replay_20261117/code_snapshot/vendor/smartgrids/vqvae")
    expected_vendor = (snapshot/vendor_rel).resolve()
    source_files = read(snapshot.parent/"manifest.json")["source_and_input_sha256"]
    vendor_identity = {}
    for path in expected_vendor.glob("*.py"):
        record = identity(path)
        if record["sha256"] != source_files[str(das.ROOT/vendor_rel/path.name)]:
            raise ValueError("Frozen vendor source differs")
        vendor_identity[path.name] = record
    sys.path.insert(0, str(expected_vendor.parent))
    import vqvae
    if expected_vendor not in [Path(x).resolve() for x in vqvae.__path__]:
        raise ValueError("Wrong frozen model vendor")
    contract = read(das.MATURE/"decoder_contract.json")
    receiver = das.MATURE/"receiver.pt"
    registry = (das.MATURE/"registry.zlib").read_bytes()
    verify(receiver, dict(bytes=receiver.stat().st_size, sha256=contract["model_sha256"]))
    verify(das.MATURE/"registry.zlib", dict(bytes=len(registry), sha256=contract["registry_sha256"]))
    state = torch.load(receiver, map_location="cpu", weights_only=True)
    vq = FullTileVQWire.from_setup(build_model(state["config"], state, "cpu").eval().requires_grad_(False), registry)
    if vq.identifier != contract["model_sha256"]:
        raise ValueError("Registry not bound to fold0")
    history = das.OUT/"protocol.json"
    verify(history, read(das.OUT/"protocol.freeze.json"))
    wheel, = das.OUT.glob("*.whl")
    verify(wheel, read(history)["wheel"])
    with zipfile.ZipFile(wheel) as z:
        so, = [n for n in z.namelist() if n.startswith("daspack/") and n.endswith(".so")]
        if z.read(so) != Path(compute.__file__).read_bytes():
            raise ValueError("DASPack binary differs")
    selection = orcas.OUT/"selection.json"
    verify(selection, read(orcas.OUT/"selection.freeze.json"))
    ks = read(selection)["ks"]
    old_o = read(orcas.OUT/"results.json")
    verify(das.MATURE/"results.json", old_o["vq"]["identity"])
    assets = orcas.OUT/"installation"
    for name, item in old_o["installation"].items():
        verify(assets/name, item)
    verify(Path(orc.__file__), old_o["installation"]["orcas_full_coverage.py"])
    bitarray_wheel, = assets.glob("bitarray*.whl")
    with zipfile.ZipFile(bitarray_wheel) as z:
        for mod in ("_bitarray", "_util"):
            path = Path(importlib.util.find_spec("bitarray."+mod).origin)
            if z.read("bitarray/"+path.name) != path.read_bytes():
                raise ValueError("bitarray binary differs")
    apple = das.BASE/"mature/scientific_protocol.json"
    scale_entry = read(apple)["inputs"]["reference_scales"]
    scale_path = das.ROOT/scale_entry["path"]
    if identity(scale_path)["sha256"] != scale_entry["sha256"]:
        raise ValueError("Historical scale differs")
    floor = float(np.median([value for name, value in read(scale_path)["scales"].items()
                             if name.startswith("single_mode/")]))
    smf = INPUT/"samples.json"
    files = read(smf)
    if len(files) != 6 or len({(r["orientation"], r["stimulus_label_hz"]) for r in files}) != 6:
        raise ValueError("Unexpected SMF stress panel")
    for r in files:
        if r["dt_s"] != 5e-5 or r["shape"] != [551, 20000] or not r["dataset"].endswith("Strain Rate [nStrain|s]"):
            raise ValueError("Unexpected external acquisition contract")
        if identity(INPUT/r["path"])["sha256"] != r["sha256"]:
            raise ValueError("External input manifest differs")
    common = Path(__file__).stat().st_size
    install = dict(vq=old_o["vq"]["rate"]["installed_shared_bytes"]+common,
                   orc1=sum(v["bytes"] for v in old_o["installation"].values())+common,
                   daspack=wheel.stat().st_size+(das.OUT/"daspack_float32.py").stat().st_size+common)
    model = orc.load_model(assets)
    coder = DASCoder(threads=1)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    write_json(out/"protocol.json", dict(report=identity(out/"protocol.original.md"), source=identity(Path(__file__)),
               samples=identity(smf), receiver=identity(receiver), registry=identity(das.MATURE/"registry.zlib"),
               vendor=vendor_identity, ks=ks, ratios=[1, 2, 32, 64], reference_floor=floor, scale_source=identity(scale_path),
               installations=install))
    proto = identity(out/"protocol.json")
    write_json(out/"protocol.freeze.json", proto)
    rows = []
    for i, row in enumerate(files):
        folder = out/f"{i:02d}"
        folder.mkdir()
        with np.load(INPUT/row["path"], allow_pickle=False) as source:
            raw = source["data"][:, 10000:11000].copy()
        tiles = [np.ascontiguousarray(x) for x in (raw[:512], raw[512:])]
        geometry = folder/"geometry.zlib"
        geometry.write_bytes(zlib.compress(json.dumps(dict(source=row, window=10, channels=[0, 551], splits=[512, 39]),
                                              sort_keys=True, separators=(",", ":")).encode(), 6))
        def methods():
            yield "vq", None, lambda x: encode_coverage(x, vq, "full"), lambda x: decode_coverage(x, vq)
            for k in ks:
                yield "orc1", k, lambda x: orcas.wire(x, orc.project(x, model[0]), k, model)[0], lambda x: orc.decode(x, model)
            for ratio in (1, 2, 32, 64):
                yield "daspack", ratio, lambda x: das.evaluate(x, 200*ratio*floor, coder, Quantizer.Uniform)[0], lambda x: das.decode(x, coder)
        for method, point, encode, decode in methods():
            streams = [wrap(x, encode) for x in tiles]
            p = folder/f"{method}_{point}.bin"
            frames = [s[0] for s in streams]
            p.write_bytes(struct.pack("<II", *map(len, frames))+b"".join(frames))
            blob = p.read_bytes()
            a, b = struct.unpack_from("<II", blob)
            if len(blob) != 8+a+b:
                raise ValueError("Invalid SMF index")
            y = np.concatenate([unwrap(blob[8:8+a], decode), unwrap(blob[8+a:], decode)], axis=0)
            n = p.stat().st_size+geometry.stat().st_size
            rows.append(dict(file=i, orientation=row["orientation"], hz=row["stimulus_label_hz"],
                             method=method, point=point, bytes=n, bpc=8*n/raw.size,
                             total=n+install[method], side_bytes=sum(s[1] for s in streams),
                             sha=identity(p), geometry=identity(geometry), **metrics(raw, y, floor)))
    by = defaultdict(list)
    for r in rows:
        by[(r["method"], r["point"])].append(r)
    aggregate = [dict(method=m, point=k, **{x: float(np.mean([r[x] for r in rr]))
                      for x in ("bpc", "nrmse", "p90", "total")}) for (m, k), rr in by.items()]
    write_json(out/"results.json", dict(protocol=proto, rows=rows, macro=aggregate, updates=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
