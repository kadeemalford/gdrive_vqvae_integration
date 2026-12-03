"""Metadata census followed by the exact settings of report 133."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from xml.etree import ElementTree
import zipfile
import zlib

import numpy as np
import requests
import torch

from finetuning import run_external_egs_centered_confirmation as prior

b, egs, codec = prior.b, prior.egs, prior.codec
identity, verify, read, write_json = prior.identity, prior.verify, prior.read, prior.write_json
OUT = b.das.ROOT/"results/experiments/external_egs_centered_catalog_20261125"
REPORT = b.das.ROOT/"progress_reports/134-EXTERNAL_EGS_CENTERED_ORCAS_CATALOG_TEST.md"
BUCKET = "https://gdr-data-lake.s3.amazonaws.com/"


def catalog():
    prefix = egs.BASE.removeprefix(BUCKET)
    params = {"list-type": 2, "prefix": prefix, "delimiter": "/"}
    stamps = set()
    while True:
        response = requests.get(BUCKET, params=params, timeout=30)
        response.raise_for_status()
        xml = ElementTree.fromstring(response.content)
        for node in xml.findall("{*}CommonPrefixes"):
            name = node.findtext("{*}Prefix").removeprefix(prefix)
            match = re.fullmatch(r"UTC-YMD(\d{8}-HMS\d{6}\.\d{3})/", name)
            if match:
                stamps.add(match[1])
        if xml.findtext("{*}IsTruncated") == "false":
            return sorted(stamps)
        params["continuation-token"] = xml.findtext("{*}NextContinuationToken")
        if not params["continuation-token"]:
            raise ValueError("Missing S3 continuation token")


def freeze(out):
    history = prior.OUT/"protocol.json"
    verify(history, read(prior.OUT/"protocol.freeze.json"))
    old = read(history)
    plan = egs.OUT/"plan.json"
    verify(plan, read(egs.OUT/"plan.freeze.json"))
    excluded = {r["stamp"] for r in read(plan)["rows"]}
    verify(Path(prior.__file__), old["runner"])
    fit = b.OUT/"fit.json"
    verify(fit, old["fit"])
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    eligible, rejected = [], {}
    stamps = catalog()
    if not excluded.issubset(stamps):
        raise ValueError("Public catalog differs from frozen historical starts")
    for stamp in stamps:
        if stamp in excluded:
            continue
        try:
            eligible.append(prior.identify(stamp))
        except (ValueError, KeyError) as exc:
            rejected[stamp] = str(exc)
    write_json(out/"protocol.json", dict(
        report=identity(out/"protocol.original.md"), prior=identity(history),
        source=identity(Path(__file__)), catalog=stamps, excluded=sorted(excluded),
        rejected=rejected, eligible=eligible, settings={k: old[k] for k in ("k", "ratio", "sigma")},
        installations={k: n+Path(__file__).stat().st_size for k, n in old["installations"].items()}))
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))


def evaluate(out):
    from daspack import DASCoder, Quantizer, compute

    torch.set_num_threads(1)
    p = out/"protocol.json"
    verify(p, read(out/"protocol.freeze.json"))
    frozen = read(p)
    verify(Path(__file__), frozen["source"])
    verify(out/"protocol.original.md", frozen["report"])
    verify(prior.OUT/"protocol.json", frozen["prior"])
    old = read(prior.OUT/"protocol.json")
    verify(Path(prior.__file__), old["runner"])
    if len(frozen["eligible"]) < 2:
        return
    fit = b.OUT/"fit.json"
    verify(fit, old["fit"])
    check = b.OUT/"results.json"
    historical = set(read(fit)["waveforms"].values())
    for r in read(check)["rows"]:
        historical.update(r["waveforms"])
    wheel, = b.das.OUT.glob("*.whl")
    verify(wheel, read(b.das.OUT/"protocol.json")["wheel"])
    with zipfile.ZipFile(wheel) as z:
        so, = [n for n in z.namelist() if n.startswith("daspack/") and n.endswith(".so")]
        if z.read(so) != Path(compute.__file__).read_bytes():
            raise ValueError("DASPack binary differs")
    assets = b.orcas.OUT/"installation"
    for name, record in read(b.orcas.OUT/"results.json")["installation"].items():
        verify(assets/name, record)
    verify(Path(codec.__file__), identity(assets/"orcas_full_coverage.py"))
    verify(Path(b.decode.__code__.co_filename), identity(b.das.OUT/"daspack_float32.py"))
    bwheel, = assets.glob("bitarray*.whl")
    with zipfile.ZipFile(bwheel) as z:
        for mod in ("_bitarray", "_util"):
            path = Path(importlib.util.find_spec("bitarray."+mod).origin)
            if z.read("bitarray/"+path.name) != path.read_bytes():
                raise ValueError("bitarray binary differs")
    model = codec.load_model(assets)
    coder = DASCoder(threads=1)
    sigma, k, ratio = (frozen["settings"][n] for n in ("sigma", "k", "ratio"))
    paid = frozen["installations"]
    rows, rejected = [], {}
    for info in frozen["eligible"]:
        sid = info["session"]
        windows = egs.load(info)
        hashes = [hashlib.sha256(w["raw"].tobytes()).hexdigest() for w in windows]
        if len(set(hashes)) != 2 or set(hashes)&historical:
            rejected[sid] = "duplicate waveform"
            continue
        historical.update(hashes)
        tiles = [np.ascontiguousarray(t.T) for w in windows for t in np.split(w["raw"], 2, axis=0)]
        raw = np.concatenate(tiles, axis=1)
        if not np.isfinite(raw).all() or np.any((raw == 0) & np.signbit(raw)):
            rejected[sid] = "unsupported special bit patterns"
            continue
        folder = out/sid
        folder.mkdir()
        geo = folder/"geometry.zlib"
        geo.write_bytes(zlib.compress(json.dumps(dict(origin=info, starts=egs.STARTS,
                          samples=egs.LENGTH, channels=list(range(egs.WIDTH)), units="m/s"),
                          sort_keys=True, separators=(",", ":")).encode(), 6))
        means = [x.mean(axis=1, dtype="f8").astype("<f4") for x in tiles]
        for point in ("raw_64", "centered_64", "daspack_1"):
            path = folder/f"{point}.bin"
            if point == "daspack_1":
                parts = [b.das.evaluate(x, 2*ratio*sigma, coder, Quantizer.Uniform) for x in tiles]
                y = b.replay(path, [v[0] for v in parts], lambda f: b.decode(f, coder))
                np.testing.assert_array_equal(y.view("u4"), np.concatenate([v[1] for v in parts], axis=1).view("u4"))
            else:
                centered = point == "centered_64"
                inputs = [x-m[:, None] for x, m in zip(tiles, means)] if centered else tiles
                frames = [b.orcas.wire(x, codec.project(x, model[0]), k, model)[0] for x in inputs]
                y = (prior.centered_replay(path, frames, [m.tobytes() for m in means], model)
                     if centered else b.replay(path, frames, lambda f: codec.decode(f, model)))
            n = path.stat().st_size+geo.stat().st_size
            rows.append(dict(session=sid, point=point, cells=raw.size, waveforms=hashes,
                             bytes=n, bpc=8*n/raw.size, total=n+paid["daspack" if point=="daspack_1" else "orc1"],
                             file=identity(path), geometry=identity(geo), **b.summarize(raw, y, sigma)))
    write_json(out/"results.json", dict(protocol=identity(p), excluded_after_headers=rejected, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else evaluate)(args.output)
