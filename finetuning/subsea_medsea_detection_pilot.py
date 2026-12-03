"""Local development-only detector for the two Zenodo 15008561 MedSea files."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import correlate


def detect(x, dt):
    t = np.arange(round(.7/dt))*dt
    template = np.hanning(len(t))*np.sin(2*np.pi*(24*t-5*t*t/.7))
    template -= template.mean()
    scores = []
    for trace in x.T:
        windows = np.lib.stride_tricks.sliding_window_view(trace, len(t))
        norm = windows.std(axis=1)*np.sqrt(len(t))*np.linalg.norm(template)
        corr = np.abs(correlate(trace, template, mode="valid"))
        scores.append(np.divide(corr, norm, out=np.zeros_like(corr), where=norm>0))
    score = np.median(scores,axis=0)
    above = np.flatnonzero(score >= .30)
    groups = np.split(above, np.flatnonzero(np.diff(above)*dt > 1)+1)
    alarms = [float(g[np.argmax(score[g])]*dt) for g in groups if len(g)]
    return dict(alarms_s=alarms, peak=float(score.max()), peak_s=float(np.argmax(score)*dt))


def main(directory, output):
    rows = []
    for filename in ("091304.hdf5", "091315.hdf5"):
        path = directory/filename
        with h5py.File(path) as h:
            distances = h["cableSpec/sensorDistances"][:]
            indices = np.flatnonzero(np.abs(distances-35350)<=500)
            dt = float(h["header/dt"][()])
            assert len(indices) and np.all(np.diff(indices)==1) and abs(dt-.01375)<1e-10
            x = h["data"][:,indices[0]:indices[-1]+1].astype("f8")
            assert np.isfinite(x).all()
            rows.append(dict(file=filename,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        utc_epoch=float(h["header/time"][()]), unit=h["header/unit"][()].decode(),
                        dt=dt, channels=[int(indices[0]),int(indices[-1])+1],shape=list(x.shape),
                        duration_s=len(x)*dt, **detect(x, dt)))
    arrival = 2375/1490
    result = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  expected_s=arrival, matched=any(abs(a-arrival)<=1 for a in rows[0]["alarms_s"]),rows=rows)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.directory,args.output)
