"""Fixed-band and fixed f-k OOI development contrasts."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy import fft
from scipy.signal.windows import tukey

from finetuning.ooi_south_original_pilot import OUT, DIGEST, scores


def conditioned(data, dx, coherent):
    x = data.astype("f4")
    x -= x.mean(axis=1, keepdims=True, dtype="f8").astype("f4")
    x *= np.float32(2*np.pi/65536)
    x *= tukey(x.shape[0], .1).astype("f4")[:, None]
    x *= tukey(x.shape[1], .1).astype("f4")
    spec = fft.rfft2(x, workers=2)
    f = fft.rfftfreq(x.shape[1], .005)[None, :]
    keep = (f>=14)&(f<=24)
    if coherent:
        k = np.abs(fft.fftfreq(x.shape[0],dx))[:, None]
        keep = keep & (f>=1350*k) & (f<=3450*k) & (k>0)
    spec *= keep
    return fft.irfft2(spec,s=x.shape,workers=2)


def evaluate(x, dx, cut, offset, reference, coherent):
    score = scores(conditioned(x,dx,coherent)[cut])
    t = np.arange(len(score))*.1
    high = np.flatnonzero((score>=.30)&(t>=3)&(t<=57))
    groups = [g for g in np.split(high,np.flatnonzero(np.diff(high)>10)+1) if len(g)]
    peaks = [int(g[np.argmax(score[g])]) for g in groups]
    search = (t>=3)&(t<=57)
    return dict(max_score=float(score[search].max()),
                alarms=[dict(time=float(offset+t[i]),score=float(score[i])) for i in peaks],
                matches={str(shift): [float(offset+t[i]) for i in peaks if abs(offset+t[i]-reference-shift)<=1]
                         for shift in (0,10)})


def main(path):
    previous = json.loads((OUT/"raw_pilot.json").read_text())
    ref, = previous["reference"].values()
    with path.open("rb") as src:
        assert hashlib.file_digest(src,"sha256").hexdigest()==DIGEST
    with h5py.File(path) as h:
        a = h["Acquisition"]
        dx = float(a.attrs["SpatialSamplingInterval"])
        lo, hi = np.ceil(np.array([39500,42500])/dx).astype(int)
        x = a["Raw[0]/RawData"][lo:hi]
    cut = slice(previous["first"]-lo,previous["end"]-lo)
    result = dict(raw_sha256=DIGEST, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  channels=[int(lo),int(hi)], score_channels=[previous["first"],previous["end"]],
                  exact_float32=bool(np.array_equal(x.astype("f4").astype("i8"),x)),
                  reference=ref, band=evaluate(x,dx,cut,previous["offset_s"],ref,False),
                  fk=evaluate(x,dx,cut,previous["offset_s"],ref,True))
    with (OUT/"coherent_pilot.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main(Path(sys.argv[1]))
