"""Fit detector on fixed OOI background, compare frozen VQ on known injections."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

import h5py
import numpy as np
from scipy import signal
import torch

from finetuning import run_ooi_native_waveform_preflight as native


OUT = native.ROOT/"ooi_injected_event_stress_20261202"
REPORT = Path("progress_reports/150-OOI_INJECTED_EVENT_VQ_STRESS.md")
FS = 200


def trace(x, delays, template):
    n = x.shape[1]-int(delays[-1])
    aligned = np.mean([v[d:d+n] for v,d in zip(x,delays,strict=True)],axis=0,dtype="f8")
    return signal.correlate(aligned,template,mode="valid",method="direct")


def region(y):
    return y[FS//2:-FS]


def alarm(y, threshold, arrival):
    peaks = signal.find_peaks(region(np.abs(y)),height=threshold,distance=FS//2)[0]+FS//2
    candidates = [int(i) for i in peaks if arrival is not None and abs(i-arrival)<=FS//10]
    pick = min(candidates,key=lambda i:(abs(i-arrival),-abs(y[i]))) if candidates else None
    return dict(alarms=peaks.tolist(), pick=pick,
                score_at_arrival=float(abs(y[arrival])) if arrival is not None else None)


def main(path, out):
    torch.set_num_threads(4)
    source = json.loads(native.RAW_MANIFEST.read_text())["rows"][0]
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=source["sha256"]:
            raise ValueError("Wrong OOI recording")
    receiver = native.ENDPOINT/"receiver.pt"
    registry = native.ENDPOINT/"registry.zlib"
    contract = json.loads((native.ENDPOINT/"decoder_contract.json").read_text())
    if (native.identity(receiver)["sha256"]!=contract["model_sha256"]
            or native.identity(registry)["sha256"]!=contract["registry_sha256"]):
        raise ValueError("Frozen VQ installation differs")
    vendor, = (native.ENDPOINT.parent.parent/"code_snapshot").rglob("vqvae/train_vqvae.py")
    sys.path.insert(0,str(vendor.parent.parent.resolve()))
    model = torch.load(receiver,map_location="cpu",weights_only=True)
    wire = native.FullTileVQWire.from_setup(
        native.build_model(model["config"],model,"cpu"),registry.read_bytes())
    if wire.identifier!=contract["model_sha256"]:
        raise ValueError("Wrong VQ registry")
    out.mkdir(parents=True,exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    with h5py.File(path) as h:
        acq = h["Acquisition"]
        raw = acq["Raw[0]/RawData"]
        clock = acq["Raw[0]/RawDataTime"][:].astype("i8")
        dx = float(acq.attrs["SpatialSamplingInterval"])
        first = int(np.ceil(40000/dx))
        if (not np.all(np.diff(clock)==5000) or raw.shape!=(47500,12000)
                or raw.dtype!=np.dtype("i4") or acq.attrs["StartLocusIndex"]!=0):
            raise ValueError("Unexpected native grid")
        geometry = dict(orig=source["sha256"],first_channel=first,channels=64,dx_m=dx,
                        dt_us=5000,unit="rad * 2PI/2^16",tile_samples=1000)
        native.write_json(out/"protocol.json",dict(source=source,geometry=geometry,
            implementation=native.identity(Path(__file__)),reader=native.identity(Path(native.__file__)),
            protocol=native.identity(out/"protocol.original.md"),receiver=native.identity(receiver),
            registry=native.identity(registry)))
        delays = np.rint(np.arange(64)*dx*FS/1500).astype(int)
        t = np.arange(140)/FS
        chirp = signal.chirp(t,24,.70,14,method="hyperbolic")*np.hanning(len(t))
        chirp -= chirp.mean()
        chirp /= np.linalg.norm(chirp)
        fit = raw[first:first+64,:4000]
        scores = np.concatenate([region(trace(x,delays,chirp)) for x in np.split(fit,4,axis=1)])
        sigma = 1.4826*np.median(np.abs(scores-np.median(scores)))
        threshold = np.quantile(np.abs(scores),.99)
        if not (0<sigma and 0<threshold):
            raise ValueError("Degenerate background calibration")
        native.write_json(out/"calibration.json",dict(scale=float(sigma),threshold=float(threshold),
            protocol=native.identity(out/"protocol.json")))
        ledger = []
        for i in range(4,12):
            start = 1000*i
            base = raw[first:first+64,start:start+1000]
            geom = zlib.compress(json.dumps(dict(**geometry,start_us=int(clock[start])),
                                sort_keys=True,separators=(",",":")).encode(),6)
            (out/f"{i:02d}.geometry").write_bytes(geom)
            for intensity in (0,3,6,12):
                x = base.astype("i8")
                arrival = (300,500,700)[(i-4)%3] if intensity else None
                if arrival is not None:
                    pulse = np.rint(intensity*sigma*chirp).astype("i8")
                    for row, delay in zip(x,delays,strict=True):
                        j = arrival+delay
                        row[j:j+len(pulse)] += pulse
                if x.min()<-(2**31) or x.max()>=2**31:
                    raise ValueError("Injection outside native range")
                original = x.astype("i4")
                frame = native.encode_tile(original,wire)
                p = out/f"{i:02d}_{intensity:02d}.bin"
                p.write_bytes(frame)
                y = native.decode_tile(p.read_bytes(),original.shape,wire)
                error = np.abs(y.astype("i8")-x)
                ledger.append(dict(tile=i,intensity=intensity,arrival=arrival,
                    original=alarm(trace(x,delays,chirp),threshold,arrival),
                    vq=alarm(trace(y,delays,chirp),threshold,arrival),
                    bytes=p.stat().st_size+len(geom),file=native.identity(p),
                    rmse=float(np.sqrt(np.mean(error.astype("f8")**2))),
                    p90_abs=float(np.quantile(error,.9))))
    native.write_json(out/"results.json",dict(rows=ledger,cells_per_tile=64000,
        protocol=native.identity(out/"protocol.json"),calibration=native.identity(out/"calibration.json")))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("hdf5",type=Path)
    cli.add_argument("--output",type=Path,default=OUT)
    args = cli.parse_args()
    main(args.hdf5,args.output)
