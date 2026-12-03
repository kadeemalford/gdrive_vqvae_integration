"""Target-supported nominal-tone measurements on the report-138 fit objects."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

from finetuning import run_two_tile_allocation as prior

d, smf = prior.d, prior.smf
OUT = d.ROOT/"results/experiments/febus_nominal_tones_20261125_verified"
REPORT = d.ROOT/"progress_reports/139-FEBUS_NOMINAL_TONE_FIDELITY.md"


def measure(x, y, hz, dt, floor):
    phase = 2*np.pi*hz*np.arange(x.shape[1])*dt
    waves = np.stack([np.cos(phase), np.sin(phase)])
    design = np.vstack([np.ones(x.shape[1]), waves])
    inverse = np.linalg.pinv(design)
    x, y = x.astype("f8"), y.astype("f8")
    a, b = (v@inverse for v in (x, y))
    aa, bb = (v[:, 1]+1j*v[:, 2] for v in (a,b))
    tone = a[:,1:]@waves
    use = (np.abs(aa) >= 5*floor) & (tone.var(axis=1) >= .25*x.var(axis=1))
    observed = np.abs(bb) >= floor
    rest = (y-x)-(b[:,1:]-a[:,1:])@waves
    gain = np.abs(bb[use])/np.abs(aa[use])
    angles = np.where(observed[use], np.abs(np.angle(bb[use]*aa[use].conj())), np.pi)
    stats = dict(channels=len(x), supported=int(use.sum()), missing=int((use & ~observed).sum()),
                 gain=gain.tolist(), angle=angles.tolist(), sse=float(np.square((y-x)[use]).sum()),
                 residual_sse=float(np.square(rest[use]).sum()))
    return stats, np.where(use, np.abs(aa), np.nan)


def main():
    torch.set_num_threads(4)
    path = prior.OUT/"protocol.json"
    d.verify(path,d.read(prior.OUT/"protocol.freeze.json"))
    frozen = d.read(path)
    fit = d.OUT/"protocol.json"
    d.verify(fit,frozen["parent"])
    scale = d.read(d.BASE/"mature/scientific_protocol.json")["inputs"]["reference_scales"]
    scale_path = d.ROOT/scale["path"]
    assert d.identity(scale_path)["sha256"] == scale["sha256"]
    floors = d.read(scale_path)["scales"]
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
    d.write_json(OUT/"protocol.json",dict(source=d.identity(Path(__file__)),parent=d.identity(path),
                 report=d.identity(OUT/"protocol.original.md"),scale=d.identity(scale_path), contract=contract))
    proto = d.identity(OUT/"protocol.json")
    d.write_json(OUT/"protocol.freeze.json",proto)
    rows = []
    for r in d.read(fit)["fit"]:
        rec = dict(file=r["drive_id"],group=r["group_id"],title=r["title"])
        rows.append(rec)
        hz = re.search(r"(\d+)Hz",r["title"])
        if not hz or int(hz[1])*float(r["dt_s"]) >= .5:
            rec["excluded"]="no label" if not hz else "Nyquist"
            continue
        rec.update(hz=int(hz[1]),tiles=[])
        amplitudes=[]
        for suffix in ("w00.npz","w01.npz"):
            s = r["sample_path"].removesuffix("w00.npz")+suffix
            d.verify(d.ROOT/s,frozen["inputs"][s])
            x=d.tile({**r,"sample_path":s})
            y=smf.decode_coverage(smf.encode_coverage(x,wire,"full"),wire)
            stats,amp=measure(x,y,rec["hz"],float(r["dt_s"]),floors[r["group_id"]])
            rec["tiles"].append(stats)
            amplitudes.append(amp)
        a,b=amplitudes
        both=np.isfinite(a)&np.isfinite(b)
        rec["common_channels"]=int(both.sum())
        rec["target_variation"]=float(np.median(np.abs(a[both]-b[both])/a[both])) if both.any() else None
    d.write_json(OUT/"results.json",dict(protocol=proto,rows=rows))


if __name__=="__main__":
    main()
