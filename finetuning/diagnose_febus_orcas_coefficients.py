"""Fit-only attribution; exact coefficients are not a coded operating point."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from compression import orcas_full_coverage as codec
from finetuning import run_febus_orcas_benchmark as experiment
from finetuning import run_febus_daspack_benchmark as shared

identity, read, verify, write_json = shared.identity, shared.read, shared.verify, shared.write_json


def main(out, orcas):
    torch.set_num_threads(1)
    original = orcas/"protocol.json"
    selection = orcas/"selection.json"
    verify(original, read(orcas/"protocol.freeze.json"))
    verify(selection, read(orcas/"selection.freeze.json"))
    chosen = read(selection)
    verify(original, chosen["protocol"])
    prior = shared.OUT/"protocol.json"
    verify(prior, read(original)["cohort"])
    cohort = read(prior)
    fit = cohort["fit"]
    if len(fit) != 30 or {r["drive_id"] for r in fit} & {r["drive_id"] for r in cohort["check"]}:
        raise ValueError("Fit files are not disjoint")
    meta = read(shared.BASE/"mature/scientific_protocol.json")["inputs"]
    paths = {}
    for key in ("channel_maps", "reference_scales"):
        paths[key] = shared.ROOT/meta[key]["path"]
        if identity(paths[key])["sha256"] != meta[key]["sha256"]:
            raise ValueError("Frozen metadata changed")
    maps = {r["channel_map_id"]: r for r in map(json.loads, paths["channel_maps"].read_text().splitlines())}
    scales = read(paths["reference_scales"])["scales"]
    model = codec.load_model(orcas/"installation")
    ks = sorted({1024, *chosen["ks"]})
    out.mkdir(parents=True, exist_ok=False)
    report = shared.ROOT/"progress_reports/128-FEBUS_ORCAS_COEFFICIENT_ATTRIBUTION.md"
    (out/"protocol.original.md").write_bytes(report.read_bytes())
    protocol = dict(report=identity(out/"protocol.original.md"), orcas=identity(original), selection=identity(selection),
                    source=identity(Path(__file__)), ks=ks, fit_files=len(fit), check_waveforms_read=0)
    for path in (Path(codec.__file__), Path(experiment.__file__), Path(shared.__file__)):
        verify(path, read(original)["source"][str(path.relative_to(shared.ROOT))])
    write_json(out/"protocol.json", protocol)
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
    data = []
    for row in fit:
        path = row["sample_path"]
        verify(shared.ROOT/path, cohort["inputs"][path])
        raw = shared.tile(row)
        data.append((row, raw, codec.project(raw, model[0])))
    geo = len(shared.transport(fit, maps))
    table = []
    frozen = {p["k"]: p for p in chosen["probe"]}
    for k in ks:
        coded = shared.StreamingPhysicalSummary(scales, maps)
        exact = shared.StreamingPhysicalSummary(scales, maps)
        components = Counter(geometry_bytes=geo)
        for row, raw, (gain, projected) in data:
            support, symbols, values = codec.quantize(projected, k, model[2])
            frame, parts = codec.encode(raw.shape, gain, support, symbols)
            components.update(parts)
            coded.update(row, raw, codec.decode(frame, model), len(frame))
            sparse = np.zeros(support.shape, dtype="f8")
            sparse[support] = values
            restoration = codec.unpack_patches(sparse @ model[0].T, *raw.shape)
            exact.update(row, raw, (restoration * gain[:, None]).astype("f4"), 0)
        c, e = coded.result(geo), exact.result(0)
        if c["stream_bytes"] != frozen[k]["bytes"] or not np.isclose(
                c["macro_families"], frozen[k]["nrmse"], atol=1e-12, rtol=0):
            raise ValueError("Did not reproduce frozen fit point")
        if sum(components.values()) != c["stream_bytes"]:
            raise ValueError("Stream decomposition mismatch")
        table.append(dict(k=k, quantized_nrmse=c["macro_families"], exact_nrmse=e["macro_families"],
                          quantized_families=c["families"], exact_families=e["families"],
                          quantized_bpc=c["stream_bpc"], quantized_components=components,
                          quantized_bpc_ignoring_support=8*(c["stream_bytes"]-components["support_bytes"])/c["cells"],
                          cells=c["cells"]))
    if table[-1]["exact_nrmse"] > 1e-4:
        raise ValueError("Dense numerical inversion exceeds diagnostic tolerance")
    write_json(out/"results.json", dict(protocol=identity(out/"protocol.json"), table=table, updates=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--orcas", type=Path, default=experiment.OUT)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.output, a.orcas)
