"""Frozen VQ reconstruction of a fixed, integer-native OOI development clip."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import h5py
import numpy as np
import torch

from compression.full_tile_vq_stream import FullTileVQWire
from finetuning.model_factory import build_model
from finetuning.run_feasibility_full_coverage import decode_coverage, encode_coverage
from finetuning.run_feasibility_fit_routing import identity, verify, write_json


ROOT = Path("results/experiments")
ENDPOINT = ROOT/"feasibility_context_alignment_20261118/mature/mature/endpoint"
OUT = ROOT/"ooi_native_waveform_preflight_20261201"
REPORT = Path("progress_reports/145-OOI_VQ_NATIVE_WAVEFORM_PREFLIGHT.md")
RAW_MANIFEST = ROOT/"ooi_snr_pick_replay_20261201/raw_sources.json"
INDEX = struct.Struct("<4s4I")


def encode_tile(raw, wire):
    anchor = raw[:, :1]
    residual = raw.astype("i8")-anchor
    x = residual.astype("f4")
    if not np.array_equal(x.astype("i8"), residual):
        raise ValueError("Integer residual cannot be represented as float32")
    body = anchor.astype("<i4").tobytes()+encode_coverage(x, wire, "full")
    return body+struct.pack("<I", zlib.crc32(body))


def decode_tile(payload, shape, wire):
    body = payload[:-4]
    if zlib.crc32(body) != struct.unpack("<I", payload[-4:])[0]:
        raise ValueError("Invalid OOI tile checksum")
    anchor = np.frombuffer(body, dtype="<i4", count=shape[0])
    y = decode_coverage(body[4*shape[0]:], wire)
    if y.shape != shape or not np.isfinite(y).all() or np.abs(y).max() >= 2**33:
        raise ValueError("Unexpected decoded OOI residual")
    result = np.rint(y).astype("i8")+anchor[:, None]
    if result.min() < -(2**31) or result.max() >= 2**31:
        raise ValueError("Reconstruction out of the original integer range")
    return result.astype("<i4")


def evaluate(path, out):
    torch.set_num_threads(4)
    source = json.loads(RAW_MANIFEST.read_text())["rows"][0]
    if not source["url"].endswith("2021-11-04T020414Z.h5"):
        raise ValueError("Unexpected development object")
    digest = source["sha256"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Wrong frozen HDF5")
    snap = ENDPOINT.parent.parent/"code_snapshot"
    vendor, = snap.rglob("vqvae/train_vqvae.py")
    sys.path.insert(0, str(vendor.parent.parent.resolve()))
    contract = json.loads((ENDPOINT/"decoder_contract.json").read_text())
    receiver = ENDPOINT/"receiver.pt"
    registry = ENDPOINT/"registry.zlib"
    for file, key in ((receiver, "model_sha256"), (registry, "registry_sha256")):
        if identity(file)["sha256"] != contract[key]:
            raise ValueError("Frozen VQ installation changed")
    old = json.loads((ENDPOINT/"results.json").read_text())
    model = torch.load(receiver, map_location="cpu", weights_only=True)
    wire = FullTileVQWire.from_setup(build_model(model["config"], model, "cpu"),
                                    registry.read_bytes())
    if wire.identifier != contract["model_sha256"]:
        raise ValueError("Registry is not bound to the receiver")
    with h5py.File(path) as h:
        a = h["Acquisition"]
        g = a["Raw[0]"]
        dx = float(a.attrs["SpatialSamplingInterval"])
        lo, hi = map(int, np.ceil(np.array([40000, 42000])/dx))
        time = g["RawDataTime"][:2000].astype("i8")
        ds = g["RawData"]
        unit = ds.attrs.get("RawDataUnit", g.attrs.get("RawDataUnit"))
        if (a.attrs["StartLocusIndex"] != 0 or ds.shape != (47500, 12000)
                or ds.dtype != np.dtype("int32") or not np.all(np.diff(time)==5000)
                or unit != b"rad * 2PI/2^16"):
            raise ValueError("Unexpected native acquisition")
        geometry = dict(origin=digest, first_channel=lo, stop_channel=hi, dx_m=dx,
                        start_us=int(time[0]), step_us=5000, samples=2000,
                        unit=unit.decode(), channels_per_group=[512, hi-lo-512])
        out.mkdir(parents=True, exist_ok=False)
        (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
        (out/"geometry.zlib").write_bytes(zlib.compress(json.dumps(
            geometry,sort_keys=True,separators=(",",":")).encode(),6))
        write_json(out/"protocol.json",dict(raw_sha256=digest, raw_manifest=identity(RAW_MANIFEST), geometry=geometry,
                   report=identity(out/"protocol.original.md"), receiver=identity(receiver),
                   registry=identity(registry), source=identity(Path(__file__))))
        raw = ds[lo:hi,:2000]
    places = [(slice(a,b),slice(t,t+1000)) for a,b in ((0,512),(512,len(raw))) for t in (0,1000)]
    rows = {}
    for mode in ("vq","lossless"):
        frames = []
        for place in places:
            x = raw[place]
            frames.append(encode_tile(x,wire) if mode=="vq" else zlib.compress(x.astype("<i4").tobytes(),6))
        file = out/(mode+".bin")
        file.write_bytes(INDEX.pack(b"OON1",*map(len,frames))+b"".join(frames))
        data = file.read_bytes()
        magic,*sizes = INDEX.unpack_from(data)
        if magic != b"OON1" or sum(sizes)+INDEX.size != len(data):
            raise ValueError("Invalid native index")
        y = np.empty_like(raw)
        cursor = INDEX.size
        for size, place in zip(sizes,places,strict=True):
            packet = data[cursor:cursor+size]
            shape = y[place].shape
            y[place] = (decode_tile(packet,shape,wire) if mode=="vq" else
                        np.frombuffer(zlib.decompress(packet),"<i4").reshape(shape))
            cursor += size
        if mode=="lossless":
            np.testing.assert_array_equal(raw,y)
        error = y.astype("f8")-raw
        scale = raw.std(axis=1,dtype="f8")
        valid = scale>0
        nrmse = np.sqrt(np.mean(error[valid]**2,axis=1))/scale[valid]
        n = file.stat().st_size+(out/"geometry.zlib").stat().st_size
        installation = Path(__file__).stat().st_size
        if mode=="vq":
            installation += old["rate"]["installed_shared_bytes"]
        rows[mode] = dict(bytes=n,bpc=8*n/raw.size,installation=installation,total=n+installation,
                          sse=float(np.square(error).sum()),rmse=float(np.sqrt(np.mean(error**2))),
                          mean_absolute_channel_bias=float(np.abs(error.mean(axis=1)).mean()),
                          max_error=int(np.abs(error).max()),median_nrmse=float(np.median(nrmse)),
                          p90_nrmse=float(np.quantile(nrmse,.9)),constant=int((~valid).sum()),file=identity(file))
    write_json(out/"results.json",dict(protocol=identity(out/"protocol.json"),cells=raw.size,
               anchors_bytes=8*len(raw),rows=rows,detector_evaluated=False))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("hdf5",type=Path)
    p.add_argument("--output",type=Path,default=OUT)
    args = p.parse_args()
    evaluate(args.hdf5,args.output)
