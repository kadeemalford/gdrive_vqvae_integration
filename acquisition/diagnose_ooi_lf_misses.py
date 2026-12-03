"""Diagnose fixed-map LF misses without changing the report-146 test."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np

from acquisition import compare_ooi_raw_snr as prev


def main():
    parent = json.loads((prev.OUT/"results.json").read_text())
    assert hashlib.sha256(Path(prev.__file__).read_bytes()).hexdigest() == parent["source_sha256"]
    meta = parent["map"]["map"]
    url = "https://storage.googleapis.com/noaa-passive-bioacoustic/"+quote(meta["name"])+"?generation="+meta["generation"]
    out = prev.OUT.with_name("ooi_lf_missed_pick_20261201")
    out.mkdir(exist_ok=False)
    report = Path("progress_reports/147-OOI_LF_MISSED_PICK_ATTRIBUTION.md")
    protocol = report.read_bytes()
    (out/"protocol.original.md").write_bytes(protocol)
    with prev.PublicRanges(url,limit=120<<20,etag=parent["map"]["etag"]) as remote,h5py.File(remote,"r") as ref:
        start, _, stride = map(int,ref.attrs["selected_channels"])
        lo, hi = parent["spatial_range"]
        dx = ref.attrs["dx"].item()
        mats = []
        for stamp, source in zip(("020414","020514"),parent["raw"],strict=True):
            path = Path(f"/tmp/opencode/ooi144_{stamp}.h5")
            with path.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==source["sha256"]
            with h5py.File(path) as h:
                mats.append(h["Acquisition/Raw[0]/RawData"][start+stride*lo:start+stride*hi:stride])
        a, b = parent["indices"]
        x = np.concatenate(mats,axis=1)[:,a:b]
        _, lf = next(v for v in prev.make_maps(x,dx*stride) if v[0]=="lf")
        refs = ref["SNR_lf"][prev.CHANNELS[0]:prev.CHANNELS[-1]+1:2]
        missed = []
        for ch, trace in zip(prev.CHANNELS,refs,strict=True):
            y = lf[ch-lo]
            reference, local = prev.peaks(trace), prev.peaks(y)
            known = next(r for r in parent["rows"] if r["band"]=="lf" and r["channel"]==ch)
            assert (len(reference),len(local),prev.matched(reference,local)) == (
                known["reference"],known["candidate"],known["match"])
            for i in reference:
                # Both pick lists require 3 s spacing; at 0.25 s there
                # can be no collisions, so this is the same assignment.
                nearest = int(np.min(np.abs(local-i))) if len(local) else None
                if nearest is not None and nearest<=50:
                    continue
                left,right = max(600,i-250),min(prev.N-600,i+251)
                missed.append(dict(channel=int(ch),time_s=float(i/200),
                                   nearest_pick_s=nearest/200 if nearest is not None else None,
                                   reference_db=float(trace[i]), local_max_db=float(y[left:right].max())))
    assert len(missed)==11
    (out/"results.json").write_text(json.dumps(dict(
        protocol_sha256=hashlib.sha256(protocol).hexdigest(),
        parent_sha256=hashlib.sha256((prev.OUT/"results.json").read_bytes()).hexdigest(),
        missed=missed),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
