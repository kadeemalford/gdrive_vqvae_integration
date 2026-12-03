"""First OOI South LF raw-waveform pilot on the fixed 40–42 km segment."""
import base64
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import h5py
import numpy as np
import requests

OUT = Path("results/experiments/ooi_manual_alignment_20261130")
DIGEST = "dd074023dfcd7db632910ca06f8788031efcd51c6c1502179f024c657aba3d6a"


def scores(x):
    size = 140
    t = np.arange(size)/200
    phase = 2*np.pi*(24*t-5*t*t/.7)
    chirps = np.hanning(size)*np.stack((np.cos(phase),np.sin(phase)))
    basis, _ = np.linalg.qr((chirps-chirps.mean(axis=1,keepdims=True)).T)
    blocks = []
    for start in range(0,len(x),16):
        w = np.lib.stride_tricks.sliding_window_view(x[start:start+16],size,axis=1)[:,::20].astype("f8")
        w -= w.mean(axis=2,keepdims=True)
        projection = np.linalg.norm(w@basis,axis=2)
        norm = np.linalg.norm(w,axis=2)
        blocks.append(np.median(np.divide(projection,norm,out=np.zeros_like(norm),where=norm>0),axis=0))
    return np.max(blocks,axis=0)


def main(path):
    with path.open("rb") as src:
        assert hashlib.file_digest(src,"sha256").hexdigest()==DIGEST
    label = json.loads((OUT/"manifest.json").read_text())["selected"][0]
    res = requests.get("https://storage.googleapis.com/noaa-passive-bioacoustic/"+label["name"],
                       params={"generation":label["generation"]},timeout=30)
    res.raise_for_status()
    assert base64.b64encode(hashlib.md5(res.content).digest()).decode()==label["md5Hash"]
    with h5py.File(path) as f:
        a = f["Acquisition"]
        dx = float(a.attrs["SpatialSamplingInterval"])
        assert a.attrs["StartLocusIndex"]==0
        times = a["Raw[0]/RawDataTime"][:].astype("i8")
        assert np.all(np.diff(times)==5000)
        first,end = np.ceil(np.array([40000,42000])/dx).astype(int)
        raw = a["Raw[0]/RawData"][first:end]
        assert raw.shape[1]==len(times) and raw.dtype==np.int32
    origin = datetime(2021,11,4,2,0,2,tzinfo=timezone.utc).timestamp()
    offset = times[0]/1e6-origin
    score = scores(raw)
    grid = offset+np.arange(len(score))*.1
    above = np.flatnonzero(score>=.30)
    alarms = [float(grid[g[np.argmax(score[g])]]) for g in np.split(above,np.flatnonzero(np.diff(above)>10)+1) if len(g)]
    tracks = {}
    for r in csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))):
        tm = float(r["time"])
        if r["call_type"]=="LF" and 40000<=float(r["dist"])<42000 and grid[0]<=tm<=grid[-1]:
            tracks.setdefault(r["call_id"],[]).append(tm)
    ref = {key:float(np.median(v)) for key,v in tracks.items()}
    edges = sorted((abs(tm-alarm),key,i) for key,tm in ref.items() for i,alarm in enumerate(alarms) if abs(tm-alarm)<=1)
    used, matched = set(), {}
    for _,key,i in edges:
        if i not in used and key not in matched:
            matched[key]=alarms[i]
            used.add(i)
    with (OUT/"raw_pilot.json").open("x") as f:
        json.dump(dict(raw_sha256=DIGEST,first=int(first),end=int(end),dx=dx,shape=list(raw.shape),
                       offset_s=offset,max_score=float(score.max()),grid_end=grid[-1],
                       alarms=alarms,reference=ref,matched=matched),f,indent=2)


if __name__=="__main__":
    main(Path(sys.argv[1]))
