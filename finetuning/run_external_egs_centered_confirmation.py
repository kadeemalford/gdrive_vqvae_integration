"""Fixed-setting evaluation on additional EGS recording starts."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from xml.etree import ElementTree
import zlib

import h5py
import numpy as np
import requests
import torch

from finetuning import diagnose_external_egs_dc as diag

b = diag.bench
egs, codec = b.egs, b.codec
identity, verify, read, write_json = b.identity, b.verify, b.read, b.write_json
OUT = b.das.ROOT/"results/experiments/external_egs_centered_confirmation_20261124"
REPORT = b.das.ROOT/"progress_reports/133-EXTERNAL_EGS_CENTERED_ORCAS_CONFIRMATION.md"
STAMP = ("20220225-HMS000110.249", "20220317-HMS140758.054", "20220318-HMS142935.024")
INDEX = struct.Struct("<4sIIII")


def identify(stamp):
    bucket = "https://gdr-data-lake.s3.amazonaws.com/"
    prefix = egs.BASE.removeprefix(bucket)
    query = prefix+"UTC-YMD"+stamp+"/"
    r = requests.get(bucket, params={"list-type": 2, "prefix": query, "max-keys": 1000}, timeout=30)
    r.raise_for_status()
    tree = ElementTree.fromstring(r.content)
    if tree.findtext("{*}IsTruncated") != "false":
        raise ValueError("Truncated directory listing")
    options = [e for e in tree.findall("{*}Contents")
               if "velocity_" in e.findtext("{*}Key").rsplit("/", 1)[-1]
               and e.findtext("{*}Key").endswith("_seq_00000000000.hdf5")]
    if len(options) != 1:
        raise ValueError("Not exactly one native velocity first file")
    entry, = options
    row = dict(session=stamp, stamp=stamp, role="check", key=entry.findtext("{*}Key").removeprefix(prefix),
               etag=entry.findtext("{*}ETag"))
    with egs.PublicRanges(egs.BASE+row["key"], etag=row["etag"]) as src, h5py.File(src, "r") as hdf:
        row.update(metadata=egs.inspect(hdf, row), object_bytes=src.size)
    return row


def centered_replay(path, frames, means, model):
    blobs = [mean+f for mean, f in zip(means, frames, strict=True)]
    with path.open("xb") as stream:
        stream.write(INDEX.pack(b"EGM1", *(len(x) for x in blobs))+b"".join(blobs))
    data = path.read_bytes()
    magic, *lengths = INDEX.unpack_from(data)
    side = egs.WIDTH*4
    if magic != b"EGM1" or len(data) != INDEX.size+sum(lengths) or min(lengths) <= side:
        raise ValueError("Invalid centered ORCAS framing")
    offset, decoded = INDEX.size, []
    for length in lengths:
        mean = np.frombuffer(data, "<f4", egs.WIDTH, offset)
        tile = codec.decode(data[offset+side:offset+length], model)
        decoded.append(tile + mean[:, None])
        offset += length
    return np.concatenate(decoded, axis=1)


def main(out):
    from daspack import DASCoder, Quantizer

    torch.set_num_threads(1)
    result = read(diag.OUT/"results.json")
    verify(diag.OUT/"protocol.json", result["protocol"])
    fit_path = b.OUT/"fit.json"
    verify(fit_path, read(diag.OUT/"protocol.json")["fit"])
    scale = read(fit_path)["sigma"]
    paid = read(b.OUT/"protocol.json")["installations"]
    charge = Path(__file__).stat().st_size
    paid = {m: n+charge for m, n in paid.items()}
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    eligible, rejected = [], {}
    for stamp in STAMP:
        try:
            eligible.append(identify(stamp))
        except (ValueError, KeyError, OSError, requests.RequestException) as exc:
            rejected[stamp] = str(exc)
    write_json(out/"protocol.json", dict(report=identity(out/"protocol.original.md"), runner=identity(Path(__file__)),
               k=64, ratio=1, fit=identity(fit_path), sigma=scale, installations=paid, eligible=eligible, rejected=rejected))
    protocol = identity(out/"protocol.json")
    write_json(out/"protocol.freeze.json", protocol)
    if len(eligible) < 2:
        return
    previous = set(read(fit_path)["waveforms"].values())
    for row in read(b.OUT/"results.json")["rows"]:
        previous.update(row["waveforms"])
    model = codec.load_model(b.orcas.OUT/"installation")
    coder, results = DASCoder(threads=1), []
    for info in eligible:
        windows = egs.load(info)
        hashes = [hashlib.sha256(w["raw"].tobytes()).hexdigest() for w in windows]
        if len(set(hashes)) != 2 or set(hashes)&previous:
            raise ValueError("Repeated waveform")
        previous.update(hashes)
        tiles = [np.ascontiguousarray(t.T) for w in windows for t in np.split(w["raw"], 2, axis=0)]
        raw = np.concatenate(tiles, axis=1)
        if not np.isfinite(raw).all() or np.any((raw == 0) & np.signbit(raw)):
            raise ValueError("Unsupported special values")
        folder = out/info["session"]
        folder.mkdir()
        geo = folder/"geometry.zlib"
        geo.write_bytes(zlib.compress(json.dumps(dict(origin=info, starts=egs.STARTS, samples=egs.LENGTH,
                              channels=list(range(egs.WIDTH)), units="m/s"),
                              sort_keys=True, separators=(",", ":")).encode(), 6))
        for point in ("raw_64", "centered_64", "daspack_1"):
            path = folder/f"{point}.bin"
            if point == "daspack_1":
                enc = [b.das.evaluate(x, 2*scale, coder, Quantizer.Uniform) for x in tiles]
                y = b.replay(path, [p[0] for p in enc], lambda f: b.decode(f, coder))
                np.testing.assert_array_equal(y.view("u4"), np.concatenate([p[1] for p in enc], axis=1).view("u4"))
            else:
                means = [x.mean(axis=1, dtype="f8").astype("<f4") for x in tiles]
                inputs = [x-m[:, None] for x, m in zip(tiles, means)] if point == "centered_64" else tiles
                frames = [b.orcas.wire(x, codec.project(x, model[0]), 64, model)[0] for x in inputs]
                y = (centered_replay(path, frames, [m.tobytes() for m in means], model)
                     if point == "centered_64" else b.replay(path, frames, lambda f: codec.decode(f, model)))
            size = path.stat().st_size+geo.stat().st_size
            results.append(dict(session=info["session"], point=point, waveform=hashes, file=identity(path),
                         geometry=identity(geo), cells=raw.size, transport=size, bpc=8*size/raw.size,
                         total=size+paid["daspack" if point == "daspack_1" else "orc1"],
                         **b.summarize(raw, y, scale)))
    write_json(out/"results.json", dict(protocol=protocol, rows=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=OUT)
    main(p.parse_args().output)
