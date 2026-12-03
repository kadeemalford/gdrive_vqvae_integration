"""Compare a local raw-to-SNR implementation to frozen NOAA map slices."""
import calendar
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np
from scipy import fft, signal
from scipy.ndimage import gaussian_filter, uniform_filter1d

from acquisition.public_hdf5_ranges import PublicRanges

BASE = Path("results/experiments/ooi_snr_pick_replay_20261201")
OUT = Path("results/experiments/ooi_raw_snr_pilot_20261201")
REPORT = Path("progress_reports/146-OOI_RAW_SNR_RECONSTRUCTION_PILOT.md")
CHANNELS = np.arange(7000, 7016, 2)
START = calendar.timegm((2021, 11, 4, 2, 5, 2))*1_000_000+25_000
N = 14000


def make_maps(raw, dx):
    x = raw.astype("f4")
    x -= raw.mean(axis=1, dtype="f8")[:, None].astype("f4")
    x *= signal.windows.tukey(len(x), .1).astype("f4")[:, None]
    x *= signal.windows.tukey(N, .1).astype("f4")
    spec = fft.rfft2(x, workers=2)
    f = fft.rfftfreq(N, .005)[None, :]
    k = np.abs(fft.fftfreq(len(x),dx))[:,None]
    velocity = (f>=1400*k)&(f<=3300*k)&(k>0)

    def filtered(lo, hi):
        return fft.irfft2(spec*(velocity&(f>=lo)&(f<=hi)), s=x.shape, workers=2)

    def normalize(y):
        std = y.std(axis=1,keepdims=True,dtype="f8")
        return np.divide(y,std,out=np.zeros_like(y),where=std>0)

    noise = normalize(filtered(32,48))
    noise = uniform_filter1d(np.abs(signal.hilbert(noise,axis=1)),100,axis=1,mode="constant")
    noise = np.maximum(np.abs(signal.hilbert(noise,axis=1)),1e-12)
    y = filtered(14,30)
    for name, lo, hi, seconds in (("hf",17.8,28.8,.68),("lf",14.7,21.8,.78)):
        t = np.arange(round(seconds*200))/200
        chirp = signal.chirp(t,hi,seconds,lo,method="hyperbolic")*np.hanning(len(t))
        chirp -= chirp.mean()
        correlation = signal.fftconvolve(y,chirp[None,::-1],axes=1,mode="same")
        envelope = np.maximum(np.abs(signal.hilbert(normalize(correlation),axis=1)),1e-12)
        snr = 20*np.log10(envelope/noise)
        smooth = gaussian_filter(snr,sigma=(11.3,1.7),radius=(36,4),mode="mirror")
        yield name,np.maximum(smooth,0)


def peaks(trace):
    picks = signal.find_peaks(trace,height=5,distance=600)[0]
    return picks[(picks>=600)&(picks<N-600)]


def matched(a, b):
    # Earliest feasible pairing maximizes cardinality for ordered points
    # with a common symmetric tolerance.
    i=j=n=0
    while i<len(a) and j<len(b):
        if abs(a[i]-b[j])<=50:
            i+=1
            j+=1
            n+=1
        elif a[i]<b[j]:
            i+=1
        else:
            j+=1
    return n


def main():
    refs = json.loads((BASE/"raw_sources.json").read_text())["rows"]
    source = json.loads((BASE/"020502-source.json").read_text())
    item = source["map"]
    url = "https://storage.googleapis.com/noaa-passive-bioacoustic/"+quote(item["name"])+"?generation="+item["generation"]
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/"protocol.original.md").write_bytes(REPORT.read_bytes())
    with PublicRanges(url,limit=120<<20,etag=source["etag"]) as remote,h5py.File(remote,"r") as ref:
        start, _, stride = map(int,ref.attrs["selected_channels"])
        dx = float(ref.attrs["dx"].item())
        assert ref.attrs["fs"].item()==200 and np.array_equal(ref["time"][:],np.arange(N)/200)
        lo, hi = np.ceil((np.array([39500,42500])/dx-start)/stride).astype(int)
        data_slice = slice(start+stride*lo,start+stride*hi,stride)
        raw, times = [], []
        for stamp, record in zip(("020414","020514"),refs,strict=True):
            p = Path(f"/tmp/opencode/ooi144_{stamp}.h5")
            with p.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==record["sha256"]
            with h5py.File(p) as h:
                g = h["Acquisition/Raw[0]"]
                times.append(g["RawDataTime"][:].astype("i8"))
                raw.append(g["RawData"][data_slice,:])
        t = np.concatenate(times)
        i = int(np.searchsorted(t,START))
        assert i+N<=len(t) and np.all(np.diff(t[i:i+N])==5000)
        x = np.concatenate(raw,axis=1)[:,i:i+N]
        rows = []
        for band, candidate in make_maps(x,dx*stride):
            traces=ref["SNR_"+band][CHANNELS[0]:CHANNELS[-1]+1:2,:]
            for ch, target in zip(CHANNELS,traces,strict=True):
                local = candidate[ch-lo]
                a,b = peaks(target),peaks(local)
                shift = np.sort((a+2000)%N)
                shift = shift[(shift>=600)&(shift<N-600)]
                rows.append(dict(band=band,channel=int(ch),reference=len(a),candidate=len(b),
                                 match=matched(a,b),shifted_reference=len(shift),shifted_match=matched(shift,b),
                                 rmse_db=float(np.sqrt(np.mean((target[600:-600]-local[600:-600])**2))),
                                 corr=float(np.corrcoef(target[600:-600],local[600:-600])[0,1])))
    result = dict(protocol_sha256=hashlib.sha256((OUT/"protocol.original.md").read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  raw=refs,map=source,requested_us=START,first_us=int(t[i]),indices=[i,i+N],
                  spatial_range=[int(lo),int(hi)],rows=rows)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
