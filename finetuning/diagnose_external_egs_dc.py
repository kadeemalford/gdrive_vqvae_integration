"""Fit-only reversible-centering diagnostic, no EGS check reads."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from compression import orcas_full_coverage as codec
from finetuning import run_external_egs_codec_transfer as bench

identity, verify, read, write_json = bench.identity, bench.verify, bench.read, bench.write_json
OUT = bench.das.ROOT/"results/experiments/external_egs_dc_diagnostic_20261124"
REPORT = bench.das.ROOT/"progress_reports/132-EXTERNAL_EGS_DC_DIAGNOSTIC.md"


def dc_energy(values):
    v = values.astype("f8")
    return float(np.square(v.mean(axis=1)).sum()*v.shape[1])


def main(out):
    from daspack import DASCoder, Quantizer

    torch.set_num_threads(1)
    previous = bench.OUT/"protocol.json"
    verify(previous, read(bench.OUT/"protocol.freeze.json"))
    plan = bench.egs.OUT/"plan.json"
    verify(plan, read(previous)["plan"])
    verify(Path(bench.__file__), read(previous)["runner"])
    frozen_fit = bench.OUT/"fit.json"
    verify(frozen_fit, read(bench.OUT/"fit.freeze.json"))
    fit = read(frozen_fit)
    verify(previous, fit["protocol"])
    assets = bench.orcas.OUT/"installation"
    model = codec.load_model(assets)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    write_json(out/"protocol.json", dict(report=identity(out/"protocol.original.md"), previous=identity(previous),
               fit=identity(frozen_fit), runner=identity(Path(__file__)), only_sessions=["A", "B"]))
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
    rows = []
    coder = DASCoder(threads=1)
    for row in read(plan)["rows"]:
        if row["role"] != "fit":
            continue
        windows = bench.egs.load(row)
        for w in windows:
            if hashlib.sha256(w["raw"].tobytes()).hexdigest() != fit["waveforms"][w["sample_path"]]:
                raise ValueError("Fit waveform differs")
        tiles = [np.ascontiguousarray(t.T) for w in windows for t in np.split(w["raw"], 2, axis=0)]
        raw = np.concatenate(tiles, axis=1)
        centered = [(x-x.mean(axis=1, dtype="f8").astype("<f4")[:, None],
                     x.mean(axis=1, dtype="f8").astype("<f4").tobytes()) for x in tiles]
        variants = [("raw", [(x, b"") for x in tiles]), ("centered", centered)]
        for mode, inputs in variants:
            projections = [codec.project(x, model[0]) for x, _ in inputs]
            for k in (64, 256):
                frames = [bench.orcas.wire(x, p, k, model)[0] for (x, _), p in zip(inputs, projections)]
                decoded = [codec.decode(f, model) for f in frames]
                for i, (_, side) in enumerate(inputs):
                    if side:
                        decoded[i] += np.frombuffer(side, "<f4")[:, None]
                stats = bench.summarize(raw, np.concatenate(decoded, axis=1), fit["sigma"])
                rows.append(dict(session=row["session"], point=f"{mode}_{k}",
                                 frame_bytes=sum(map(len, frames))+sum(len(s) for _, s in inputs),
                                 bias_sse=sum(dc_energy(y.astype("f8")-x) for y, x in zip(decoded, tiles)),
                                 target_dc_fraction=sum(dc_energy(x) for x in tiles)/float(np.square(raw.astype("f8")).sum()),
                                 **stats))
        for k in (1, 2):
            parts = [bench.das.evaluate(x, 2*k*fit["sigma"], coder, Quantizer.Uniform) for x in tiles]
            rows.append(dict(session=row["session"], point=f"daspack_{k}", frame_bytes=sum(len(d[0]) for d in parts),
                             **bench.summarize(raw, np.concatenate([d[1] for d in parts], axis=1), fit["sigma"])))
    write_json(out/"results.json", dict(protocol=identity(out/"protocol.json"), rows=rows, check_waveforms_read=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
