"""Report-125 secondary, fit-only selection at the historical VQ NRMSE."""
import json
from pathlib import Path
import sys

import numpy as np

from finetuning import run_febus_daspack_benchmark as benchmark
from finetuning.run_feasibility_fit_routing import identity, verify, write_json


def pick(probe, target):
    key = lambda r: (abs(r["nrmse"] - target), r["ratio"])
    lower = sorted((r for r in probe if r["nrmse"] <= target), key=key)
    higher = sorted((r for r in probe if r["nrmse"] > target), key=key)
    return sorted({r["ratio"] for r in lower[:1]+higher[:1]})


def main(wheel):
    from daspack import DASCoder, Quantizer

    main = benchmark.OUT
    verify(main/"protocol.json", benchmark.read(main/"protocol.freeze.json"))
    initial = benchmark.read(main/"protocol.json")
    verify(wheel, initial["wheel"])
    fitter, checks, maps, scales = benchmark.paths_and_rows()
    vq, geometry, _ = benchmark.historical(checks, maps)
    if fitter != initial["fit"] or checks != initial["check"]:
        raise ValueError("Contrast must reuse exactly the same participants")
    for path, record in initial["inputs"].items():
        verify(benchmark.ROOT/path, record)
    out = main/"fidelity_secondary"
    out.mkdir(exist_ok=False)
    (out/"secondary-protocol.original.md").write_bytes(benchmark.REPORT.read_bytes())
    write_json(out/"secondary_protocol.json", dict(
        source=identity(Path(__file__)), report=identity(out/"secondary-protocol.original.md"),
        primary_protocol=identity(main/"protocol.json"), target=vq["macro_families"]))
    coder, uniform = DASCoder(threads=1), Quantizer.Uniform
    data = [benchmark.tile(r) for r in fitter]
    probe = []
    for ratio in initial["grid"]:
        s = benchmark.StreamingPhysicalSummary(scales, maps)
        for row, raw in zip(fitter, data):
            frame, y, _ = benchmark.evaluate(raw, 200 * ratio * scales[row["group_id"]], coder, uniform)
            s.update(row, raw, y, len(frame))
        result = s.result(len(benchmark.transport(fitter, maps)))
        probe.append(dict(ratio=ratio, nrmse=result["macro_families"], bpc=result["stream_bpc"]))
    ratios = pick(probe, vq["macro_families"])
    write_json(out/"selection.json", dict(probe=probe, ratio=ratios,
                                         protocol=identity(out/"secondary_protocol.json")))
    write_json(out/"selection.freeze.json", identity(out/"selection.json"))
    # Delegate to exactly the original wire and physical metrics, with separate output.
    for f in ("protocol.original.md", "protocol.json", "protocol.freeze.json"):
        (out/f).write_bytes((main/f).read_bytes())
    benchmark.main("evaluate", out, wheel)
    widths = [int(r["channels"]) for r in checks]
    costs = {}
    for w in sorted(set(widths)):
        frame, restored, rec = benchmark.evaluate(np.zeros((w, 1000), "f4"), 1., coder, uniform)
        if np.count_nonzero(restored):
            raise ValueError("Zero-cost fixture did not reconstruct zero")
        costs[w] = dict(**rec, tiles=widths.count(w))
    count = sum(c["frame_bytes"]*c["tiles"] for c in costs.values()) + len(geometry)
    write_json(out/"synthetic_zero_cost.json", dict(by_width=costs, bytes=count, bpc=8*count/vq["cells"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
