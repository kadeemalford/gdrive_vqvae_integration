"""Fit-only comparison of literal absolute-error escapes against DPF1."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import zlib

import numpy as np
import torch

from compression import orcas_bounded_overlay as overlay
from finetuning import run_external_egs_centered_catalog as catalog

b, codec, egs = catalog.b, catalog.codec, catalog.egs
identity, read, verify, write_json = b.identity, b.read, b.verify, b.write_json
OUT = b.das.ROOT/"results/experiments/external_egs_orcas_bounded_20261125"
REPORT = b.das.ROOT/"progress_reports/135-EXTERNAL_EGS_ORCAS_ABSOLUTE_ERROR_GUARD.md"


def main(out):
    from daspack import DASCoder, Quantizer

    torch.set_num_threads(1)
    p = catalog.OUT/"protocol.json"
    verify(p, read(catalog.OUT/"protocol.freeze.json"))
    previous = read(p)
    fit = b.OUT/"fit.json"
    verify(fit, read(b.OUT/"fit.freeze.json"))
    frozen = read(fit)
    history = egs.OUT/"plan.json"
    verify(history, read(egs.OUT/"plan.freeze.json"))
    settings = previous["settings"]
    if settings != dict(sigma=frozen["sigma"], k=64, ratio=1):
        raise ValueError("Wrong frozen parameters")
    model = codec.load_model(b.orcas.OUT/"installation")
    coder = DASCoder(threads=1)
    step = float(np.float32(2*frozen["sigma"]))
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    common_reader = Path(__file__).stat().st_size
    paid = {m: n+common_reader for m, n in previous["installations"].items()}
    paid["orc1"] += Path(overlay.__file__).stat().st_size
    protocol_path = out/"protocol.json"
    write_json(protocol_path, dict(report=identity(out/"protocol.original.md"), fit=identity(fit),
               history=identity(history), parent=identity(p), source=identity(Path(__file__)),
               reader=identity(Path(overlay.__file__)), epsilon=step/2, installations=paid))
    write_json(out/"protocol.freeze.json", identity(protocol_path))
    records = []
    for row in (r for r in read(history)["rows"] if r["role"] == "fit"):
        windows = egs.load(row)
        for w in windows:
            if hashlib.sha256(w["raw"].tobytes()).hexdigest() != frozen["waveforms"][w["sample_path"]]:
                raise ValueError("Unexpected fit waveform")
        tiles = [np.ascontiguousarray(x.T) for w in windows for x in np.split(w["raw"], 2, axis=0)]
        raw = np.concatenate(tiles, axis=1)
        sid = row["session"]
        folder = out/sid
        folder.mkdir()
        geo = folder/"geometry.zlib"
        geo.write_bytes(zlib.compress(json.dumps(dict(origin=row, starts=egs.STARTS,
                          samples=egs.LENGTH, channels=list(range(egs.WIDTH)), units="m/s"),
                          sort_keys=True, separators=(",", ":")).encode(), 6))
        results, orc_frames = Counter(), []
        for tile in tiles:
            mean = tile.mean(axis=1, dtype="f8").astype("<f4")
            x = tile-mean[:, None]
            f = b.orcas.wire(x, codec.project(x, model[0]), 64, model)[0]
            frame, cost = overlay.encode(f, mean, tile, model, step/2)
            orc_frames.append(frame)
            results.update(cost)
        das_frames = [b.das.evaluate(x, step, coder, Quantizer.Uniform)[0] for x in tiles]
        for name, frames, reader in (("orc1", orc_frames, lambda x: overlay.decode(x, model)),
                                      ("daspack", das_frames, lambda x: b.decode(x, coder))):
            file = folder/f"{name}.bin"
            y = b.replay(file, frames, reader)
            if np.any(np.abs(y.astype("f8")-raw) > step/2):
                raise ValueError("Absolute-error guarantee violated")
            transport = file.stat().st_size+geo.stat().st_size
            records.append(dict(session=sid, point=name, cells=raw.size, bytes=transport,
                                total=transport+paid[name], file=identity(file), geometry=identity(geo),
                                overlay=dict(results) if name == "orc1" else None,
                                **b.summarize(raw, y, frozen["sigma"])))
    write_json(out/"results.json", dict(protocol=identity(protocol_path), rows=records, check_waveforms_read=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=OUT)
    main(cli.parse_args().output)
