"""Perfect-offset upper bound on fit-only VQ error reduction."""
from pathlib import Path
import sys

import numpy as np
import torch

from finetuning import run_two_tile_allocation as allocation

d, smf = allocation.d, allocation.smf
OUT = d.ROOT/"results/experiments/febus_dc_error_opportunity_20261125"
REPORT = d.ROOT/"progress_reports/140-FEBUS_DC_ERROR_OPPORTUNITY.md"


def main():
    torch.set_num_threads(4)
    pp = allocation.OUT/"protocol.json"
    d.verify(pp, d.read(allocation.OUT/"protocol.freeze.json"))
    prev = d.read(pp)
    d.verify(d.OUT/"protocol.json", prev["parent"])
    base = d.read(allocation.OUT/"results.json")
    d.verify(pp,base["protocol"])
    by_id = {r["file"]:r["base"] for r in base["objects"]}
    meta = d.read(d.BASE/"mature/scientific_protocol.json")["inputs"]["reference_scales"]
    scales_path = d.ROOT/meta["path"]
    assert d.identity(scales_path)["sha256"] == meta["sha256"]
    scales = d.read(scales_path)["scales"]
    vendor, = (d.MATURE.parent.parent/"code_snapshot").rglob("vqvae/train_vqvae.py")
    sys.path.insert(0,str(vendor.parent.parent))
    contract = d.read(d.MATURE/"decoder_contract.json")
    for name,key in (("receiver.pt","model_sha256"),("registry.zlib","registry_sha256")):
        assert d.identity(d.MATURE/name)["sha256"] == contract[key]
    state = torch.load(d.MATURE/"receiver.pt",map_location="cpu",weights_only=True)
    wire = smf.FullTileVQWire.from_setup(smf.build_model(state["config"],state,"cpu"),
                                         (d.MATURE/"registry.zlib").read_bytes())
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/"protocol.original.md").write_bytes(REPORT.read_bytes())
    d.write_json(OUT/"protocol.json",dict(parent=d.identity(pp),source=d.identity(Path(__file__)),
                 report=d.identity(OUT/"protocol.original.md"),scale=d.identity(scales_path),contract=contract))
    proto=d.identity(OUT/"protocol.json")
    d.write_json(OUT/"protocol.freeze.json",proto)
    rows=[]
    for row in d.read(d.OUT/"protocol.json")["fit"]:
        residuals, data = [], []
        for suffix in ("w00.npz","w01.npz"):
            p=row["sample_path"].removesuffix("w00.npz")+suffix
            d.verify(d.ROOT/p,prev["inputs"][p])
            x=d.tile({**row,"sample_path":p})
            y=smf.decode_coverage(smf.encode_coverage(x,wire,"full"),wire)
            residuals.append(x.astype("f8")-y)
            data.append(x)
        errors=np.stack(residuals)
        centered=errors-errors.mean(axis=2,keepdims=True)
        reference=by_id[row["drive_id"]]
        denominator=np.maximum(np.std(np.concatenate(data,axis=1),axis=1,dtype="f8"),scales[row["group_id"]])
        def measure(e):
            return float(np.mean(np.sqrt(np.mean(e*e,axis=(0,2)))/denominator))
        measured=measure(errors)
        np.testing.assert_allclose(measured,reference["nrmse"],rtol=1e-10,atol=1e-12)
        rows.append(dict(file=row["drive_id"],group=row["group_id"],base=measured,optimal=measure(centered),
                         second=measure(errors[1:]), lagged=measure(errors[1:]-errors[:1].mean(axis=2,keepdims=True)),
                         sse=float(np.square(errors).sum()),dc_sse=float((np.square(errors.mean(axis=2))*1000).sum()),
                         bytes=reference["bytes"],literal_offset_bytes=4*errors.shape[1]*2))
    scores={k:allocation.macro_scores([dict(group_id=r["group"],nrmse_star_macro_channels=r[k]) for r in rows])
            for k in ("base","optimal","second","lagged")}
    d.write_json(OUT/"results.json",dict(protocol=proto,scores=scores,rows=rows))


if __name__=="__main__":
    main()
