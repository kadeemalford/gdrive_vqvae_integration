"""Pair already accumulated channel metrics; do not load any waveform."""
import argparse
from pathlib import Path
import re

import numpy as np

from finetuning.run_feasibility_fit_routing import identity, verify, write_json
from finetuning.run_febus_daspack_benchmark import MATURE, OUT as DAS, read


def index(report):
    result = {}
    for rec in report["records"]:
        key = rec["group_id"], rec["drive_id"]
        data = dict(zip(rec["source_channel_indices"], rec["channels"], strict=True))
        if key in result or len(data) != len(rec["channels"]):
            raise ValueError("Duplicate physical record")
        result[key] = data
    return result


def audit(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("Unpaired files")
    bands = {"weak": [], "strong": []}
    for key, x in reference.items():
        y = candidate[key]
        if x.keys() != y.keys():
            raise ValueError("Unpaired channels")
        for channel in x:
            a, b = x[channel], y[channel]
            if a["cells"] != b["cells"]:
                raise ValueError("Unpaired cell count")
            np.testing.assert_allclose([a["target_energy"], a["target_std"]],
                                       [b["target_energy"], b["target_std"]], rtol=1e-12, atol=0)
        ordered = sorted(x, key=lambda i: (x[i]["target_std"], i))
        n = len(ordered)//4
        if n:
            for label, subset in (("weak", ordered[:n]), ("strong", ordered[-n:])):
                a, b = (float(np.mean([r[i]["nrmse_star"] for i in subset])) for r in (x, y))
                bands[label].append(dict(group_id=key[0], drive_id=key[1], channels=n, vq=a, candidate=b))
    return {key: dict(pairs=len(rows), channels=sum(r["channels"] for r in rows),
                      vq=float(np.mean([r["vq"] for r in rows])),
                      candidate=float(np.mean([r["candidate"] for r in rows])),
                      lower=sum(r["candidate"] < r["vq"] for r in rows),
                      equal=sum(r["candidate"] == r["vq"] for r in rows),
                      higher=sum(r["candidate"] > r["vq"] for r in rows), detail=rows)
            for key, rows in bands.items()}


def metrics(report, indexed, dominant, common_unit):
    fields = ("supported_amplitude_rmse", "missing_phase_energy_fraction",
              "phase_penalty_radians_missing_pi", "supported_complex_rmse")
    groups = {}
    for group, guard in report["coverage_guards"].items():
        channels = [c for (g, _), records in indexed.items() if g == group
                    for c in records.values()]
        groups[group] = dict(files=sum(g == group for g, _ in indexed), channels=len(channels),
                             cells=sum(c["cells"] for c in channels), p90_nrmse=guard["p90_channel_nrmse_star"],
                             mean_absolute_channel_bias=float(np.mean([abs(c["bias"]) for c in channels])),
                             max_error=guard["max_error"], sse=guard["sse"],
                             spectral={band: {f: v[f] for f in fields} for band, v in guard["spectral"].items()})
    concentration = None
    if common_unit:
        concentration = groups[dominant]["sse"]/sum(g["sse"] for g in groups.values())
    return dict(groups=groups, sse_share_in_highest_energy_group=concentration)


def main(orcas, output):
    prior = DAS/"protocol.json"
    verify(prior, read(DAS/"protocol.freeze.json"))
    rows = read(prior)["check"]
    dataset_names = sorted({r["dataset"].rsplit("/", 1)[-1] for r in rows})
    units = sorted({re.sub(r" Ch[0-9]+$", "", name) for name in dataset_names})
    rid = read(orcas/"results.json")
    verify(orcas/"selection.json", rid["selection"])
    chosen = read(orcas/"selection.json")["selected"]
    secondary = DAS/"fidelity_secondary"
    das_point = next(p for p in read(secondary/"results.json")["daspack"] if p["ratio"] == 1.)
    vq_path = MATURE/"results.json"
    verify(vq_path, rid["vq"]["identity"])
    vq = read(vq_path)
    ref = index(vq)
    energies = {g: sum(c["target_energy"] for (key, _), records in ref.items() if g == key
                       for c in records.values()) for g in vq["groups"]}
    dominant = max(energies, key=energies.get) if len(units) == 1 else None
    paths = [("DASPack_eps_sigma_1", secondary/"ratio_1/results.json", das_point["result"])]
    for k in sorted({k for side, k in chosen.items() if side.startswith("bpc_") and k is not None}):
        point = next(p for p in rid["orcas"] if p["k"] == k)
        paths.append((f"ORC1_k_{k}", orcas/f"k_{k}/results.json", point["result"]))
    result = dict(units=units, dataset_names=dataset_names,
                  dominant_energy_group=dominant, target_energy=energies,
                  source=identity(Path(__file__)), selection=rid["selection"], cohort=identity(prior),
                  protocol=identity(output.parent/"protocol.original.md"),
                  reference=dict(input=identity(vq_path), **metrics(vq, ref, dominant, len(units) == 1)),
                  paired={})
    for name, path, expected in paths:
        verify(path, expected)
        point = read(path)
        indexed = index(point)
        result["paired"][name] = dict(input=expected, bands=audit(ref, indexed),
                                       **metrics(point, indexed, dominant, len(units) == 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--orcas", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.orcas, args.output)
