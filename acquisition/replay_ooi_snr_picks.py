"""Compare author peak indices with fixed-rule replay on NOAA SNR maps."""
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import requests
from scipy.signal import find_peaks

from acquisition.public_hdf5_ranges import PublicRanges

OUT = Path("results/experiments/ooi_snr_pick_replay_20261201")
MANIFEST = Path("results/experiments/ooi_manual_alignment_20261130/manifest.json")
REPORT = Path("progress_reports/144-OOI_SNR_PICK_REPLAY.md")
STAMPS = ("02:05:02", "02:08:22")
CHANNELS = np.arange(7000, 7016, 2)


def main():
    catalog = json.loads(MANIFEST.read_text())
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT/"protocol.original.md").write_bytes(REPORT.read_bytes())
    rows = []
    for stamp in STAMPS:
        full = "2021-11-04_"+stamp
        item, = [i for i in catalog["files"] if i["name"].endswith("South_"+full.replace(":","-")+".nc")]
        url = "https://storage.googleapis.com/noaa-passive-bioacoustic/"+item["name"]+"?generation="+item["generation"]
        peak_url = catalog["selected"][1]["url"].replace("02:00:02", stamp)
        resp = requests.get(peak_url, timeout=45)
        resp.raise_for_status()
        with PublicRanges(url,limit=240<<20) as remote, h5py.File(remote,"r") as maps, h5py.File(io.BytesIO(resp.content),"r") as ref:
            assert remote.size == int(item["size"])
            for k in ("fs","data_shape","selected_channels","fileBeginTimeUTC","cablename","dx"):
                np.testing.assert_array_equal(ref.attrs[k], maps.attrs[k])
            assert ref.attrs["fileBeginTimeUTC"].decode()==full and ref.attrs["fs"].item()==200
            for band in ("lf","hf"):
                series = maps["SNR_"+band][CHANNELS[0]:CHANNELS[-1]+1:2,:]
                pos, times = ref["peaks_indexes_tp_"+band.upper()][:]
                snr = ref["SNR_"+band][:]
                for ch, signal in zip(CHANNELS,series):
                    indices = times[pos==ch]
                    expected = set(map(int, indices))
                    actual = set(map(int,find_peaks(signal,height=5,distance=600)[0]))
                    dif = np.abs(signal[indices]-snr[pos==ch])
                    rows.append(dict(time=full,band=band,channel=int(ch),matches=len(actual & expected),
                                     extra=len(actual-expected),missing=len(expected-actual),
                                     n_nonfinite=int((~np.isfinite(signal)).sum()),
                                     max_published_snr_diff=float(dif.max()) if len(dif) else None,
                                     trace_sha256=hashlib.sha256(signal.tobytes()).hexdigest()))
            (OUT/(stamp.replace(":","")+"-source.json")).write_text(json.dumps(dict(map=item,etag=remote.etag,
                    bytes_read=remote.transferred,picks=peak_url,peak_sha256=hashlib.sha256(resp.content).hexdigest()),indent=2))
    (OUT/"results.json").write_text(json.dumps(dict(rows=rows,
        protocol_sha256=hashlib.sha256((OUT/"protocol.original.md").read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
