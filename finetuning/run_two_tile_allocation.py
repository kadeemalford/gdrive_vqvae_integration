"""Exhaustive per-object allocation on two consecutive fit windows."""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from daspack import DASCoder, Quantizer

from finetuning import run_external_smf_codec_matrix as smf
from finetuning.run_lifting_study import macro_scores

d, o = smf.das, smf.orcas
OUT = d.ROOT/"results/experiments/febus_two_tile_allocation_20261125"
REPORT = d.ROOT/"progress_reports/138-FEBUS_TWO_TILE_ALLOCATION.md"


def main():
    torch.set_num_threads(4)
    meta = d.read(d.BASE/"mature/scientific_protocol.json")["inputs"]
    def source(key):
        path = d.ROOT/meta[key]["path"]
        if d.identity(path)["sha256"] != meta[key]["sha256"]:
            raise ValueError(key)
        return path
    scales = d.read(source("reference_scales"))["scales"]
    import json
    maps = {r["channel_map_id"]: r for r in map(json.loads, source("channel_maps").read_text().splitlines())}
    with source("manifest").open() as f:
        manifest = {r["sample_path"]: r for r in csv.DictReader(f)}
    plan = d.OUT/"protocol.json"
    d.verify(plan, d.read(d.OUT/"protocol.freeze.json"))
    pairs = []
    for r in d.read(plan)["fit"]:
        first = r["sample_path"]
        second = first.removesuffix("w00.npz")+"w01.npz"
        s = manifest[second]
        if (r != manifest[first] or any(s[k] != r[k] for k in ("drive_id","block_index","channel_map_id","split","fold","spatial_region_index"))
                or int(s["time_start"])-int(r["time_start"]) < 1000):
            raise ValueError("Invalid adjacent pair")
        pairs.append([r,s])
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT/"protocol.original.md").write_bytes(REPORT.read_bytes())
    d.write_json(OUT/"protocol.json", dict(source=d.identity(Path(__file__)), report=d.identity(OUT/"protocol.original.md"),
                 inputs={r["sample_path"]:d.identity(d.ROOT/r["sample_path"]) for pair in pairs for r in pair}, parent=d.identity(plan)))
    d.write_json(OUT/"protocol.freeze.json",d.identity(OUT/"protocol.json"))
    snap = d.MATURE.parent.parent/"code_snapshot"
    vendor, = snap.rglob("vqvae/train_vqvae.py")
    sys.path.insert(0,str(vendor.parent.parent))
    contract = d.read(d.MATURE/"decoder_contract.json")
    for name,key in (("receiver.pt","model_sha256"),("registry.zlib","registry_sha256")):
        assert d.identity(d.MATURE/name)["sha256"] == contract[key]
    state=torch.load(d.MATURE/"receiver.pt",map_location="cpu",weights_only=True)
    vq=smf.FullTileVQWire.from_setup(smf.build_model(state["config"],state,"cpu"),(d.MATURE/"registry.zlib").read_bytes())
    model=smf.orc.load_model(o.OUT/"installation")
    coder=DASCoder(threads=1)
    install={"V":114010264,"O":4541810,"D":403724}
    results=[]
    for pair in pairs:
        scale=scales[pair[0]["group_id"]]
        data=[d.tile(r) for r in pair]
        if any(not np.isfinite(x).all() or np.any((x==0)&np.signbit(x)) for x in data):
            raise ValueError("Nonfinite or negative-zero source")
        denom=np.maximum(np.std(np.concatenate(data,axis=1),axis=1,dtype="f8"),scale)
        menus=[]
        for x in data:
            frame=smf.encode_coverage(x,vq,"full")
            outputs={"V":(frame,smf.decode_coverage(frame,vq))}
            projection=smf.orc.project(x,model[0])
            for k in (32,64,128,256):
                frame=o.wire(x,projection,k,model)[0]
                outputs[f"O{k}"]=(frame,smf.orc.decode(frame,model))
            for k in (1,2,32,64):
                frame,y,_=d.evaluate(x,200*k*scale,coder,Quantizer.Uniform)
                outputs[f"D{k}"]=(frame,y)
            menus.append({n:(f,np.square(y.astype("f8")-x).sum(axis=1)) for n,(f,y) in outputs.items()})
        geo=len(d.transport(pair,maps))
        candidates=[]
        for a,b in itertools.product(*menus):
            lhs,rhs=menus[0][a],menus[1][b]
            channels=np.sqrt((lhs[1]+rhs[1])/2000)/denom
            size=geo+8+len(lhs[0])+len(rhs[0])
            candidates.append(dict(modes=[a,b],bytes=size,total=size+sum(install[n] for n in {a[0],b[0]}),
                                   nrmse=float(channels.mean()),p90=float(np.quantile(channels,.9))))
        base=candidates[0]
        assert base["modes"]==["V","V"]
        best={}
        for field in ("bytes","total"):
            best[field]=min((c for c in candidates if c[field]<=base[field]),key=lambda c:(c["nrmse"],c[field]))
        results.append(dict(file=pair[0]["drive_id"],group=pair[0]["group_id"],base=base,best=best,candidates=candidates))
    scores={}
    for mode in ("base","bytes","total"):
        scores[mode]=macro_scores([dict(group_id=r["group"],nrmse_star_macro_channels=(
              r["base"] if mode=="base" else r["best"][mode])["nrmse"]) for r in results])
    d.write_json(OUT/"results.json",dict(protocol=d.identity(OUT/"protocol.json"),scores=scores,objects=results))


if __name__=="__main__":
    main()
