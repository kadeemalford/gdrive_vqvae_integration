"""Full-aperture replay with the published quadrant mask convention."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np
from scipy import fft, signal
from scipy.ndimage import gaussian_filter, uniform_filter1d

from acquisition import compare_ooi_raw_snr as local

OUT = local.OUT.with_name("ooi_full_aperture_20261201")
REPORT = Path("progress_reports/148-OOI_FULL_APERTURE_LF_MAP.md")


def filter_rows(spectrum, dx, band, crop):
    rows, cols = spectrum.shape
    half_row, half_col = rows//2, cols//2
    k = fft.fftshift(fft.fftfreq(rows, dx))[half_row:, None]
    f = fft.fftshift(fft.fftfreq(cols, .005))[None, half_col:]
    quadrant = ((k>f/3300)&(k<f/1400)&(f>=band[0])&(f<band[1])).astype("f4")
    gaussian_filter(quadrant,40,mode="mirror",output=quadrant)
    shifted = (np.arange(cols)+half_col)%cols
    mask_col = np.maximum(shifted,cols-1-shifted)-half_col
    work = np.empty_like(spectrum)
    for start in range(0,rows,128):
        stop = min(start+128,rows)
        index = (np.arange(start,stop)+half_row)%rows
        mask_row = np.maximum(index,rows-1-index)-half_row
        value = spectrum[start:stop]*quadrant[mask_row[:,None],mask_col]
        # The reference adds its positive quadrant to its row reflection.
        # For an odd number of rows the center row is counted twice.
        if rows%2:
            value[index==half_row] *= 2
        work[start:stop] = value
    del quadrant
    y = fft.ifft2(work,workers=4,overwrite_x=True)
    return y[crop].real.copy()


def normalize(x):
    std = x.std(axis=1,keepdims=True,dtype="f8")
    return np.divide(x,std,out=np.zeros_like(x),where=std>0)


def main():
    parent_path = local.OUT/"results.json"
    parent = json.loads(parent_path.read_text())
    meta = parent["map"]["map"]
    url = "https://storage.googleapis.com/noaa-passive-bioacoustic/"+quote(meta["name"])+"?generation="+meta["generation"]
    OUT.mkdir(exist_ok=False)
    (OUT/"protocol.original.md").write_bytes(REPORT.read_bytes())
    with local.PublicRanges(url,limit=120<<20,etag=parent["map"]["etag"]) as remote,h5py.File(remote,"r") as ref:
        start, stop, stride = map(int,ref.attrs["selected_channels"])
        nx, nt = map(int,ref.attrs["data_shape"])
        dx = ref.attrs["dx"].item()*stride
        assert nx==len(range(start,stop,stride)) and nt==local.N
        i, end = parent["indices"]
        n0 = 12000-i
        assert 0<n0<nt and end<=24000
        x = np.empty((nx,nt),dtype="complex64")
        taper = signal.windows.tukey(nt,.03).astype("f4")
        with ExitStack() as stack:
            datasets = []
            for stamp, source in zip(("020414","020514"),parent["raw"],strict=True):
                path = Path(f"/tmp/opencode/ooi144_{stamp}.h5")
                with path.open("rb") as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==source["sha256"]
                h = stack.enter_context(h5py.File(path))
                datasets.append(h["Acquisition/Raw[0]/RawData"])
            for j in range(0,nx,256):
                k = min(j+256,nx)
                region = slice(start+j*stride,start+k*stride,stride)
                block = np.concatenate((datasets[0][region,i:],datasets[1][region,:end-12000]),axis=1).astype("f8")
                block -= block.mean(axis=1,keepdims=True)
                x[j:k] = block*taper
        spectrum = fft.fft2(x,workers=4,overwrite_x=True)
        del x
        ch0,ch1 = int(local.CHANNELS[0])-4,int(local.CHANNELS[-1])+5
        crop = slice(ch0,ch1)
        noise = normalize(filter_rows(spectrum,dx,(32,48),crop))
        noise = uniform_filter1d(np.abs(signal.hilbert(noise,axis=1)),100,axis=1,mode="constant")
        noise = np.maximum(np.abs(signal.hilbert(noise,axis=1)),1e-12)
        y = filter_rows(spectrum,dx,(14,30),crop)
        del spectrum
        rows = []
        for band, lo, hi, sec in (("hf",17.8,28.8,.68),("lf",14.7,21.8,.78)):
            t = np.arange(round(sec*200))/200
            chirp = signal.windows.hann(len(t))*signal.chirp(t,hi,sec,lo,method="hyperbolic")
            chirp -= chirp.mean()
            c = normalize(signal.fftconvolve(y,chirp[None,::-1],axes=1,mode="same"))
            snr = 20*np.log10(np.maximum(np.abs(signal.hilbert(c,axis=1)),1e-12)/noise)
            snr = np.maximum(gaussian_filter(snr,(11.3,1.7),radius=(36,4),mode="mirror"),0)
            traces = ref["SNR_"+band][local.CHANNELS[0]:local.CHANNELS[-1]+1:2,:]
            for ch, target in zip(local.CHANNELS,traces,strict=True):
                v = snr[ch-ch0]
                a,b = local.peaks(target),local.peaks(v)
                shift = np.sort((a+2000)%nt)
                shift = shift[(shift>=600)&(shift<nt-600)]
                rows.append(dict(band=band,channel=int(ch),reference=len(a),candidate=len(b),
                                 match=local.matched(a,b),shifted_match=local.matched(shift,b),
                                 shifted_reference=len(shift),
                                 rmse_db=float(np.sqrt(np.mean((target[600:-600]-v[600:-600])**2))),
                                 corr=float(np.corrcoef(target[600:-600],v[600:-600])[0,1])))
    manifest = dict(parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
                    protocol_sha256=hashlib.sha256((OUT/"protocol.original.md").read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    first_us=parent["first_us"],shape=[nx,nt],rows=rows)
    (OUT/"results.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
