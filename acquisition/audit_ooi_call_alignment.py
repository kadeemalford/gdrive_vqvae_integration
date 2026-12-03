"""Check DCLDE manual tracks against independently stored original-signal picks."""
import csv
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import requests
from scipy.spatial import cKDTree

PREFIX = "dclde/2027/dclde_2027_das-finwhale-localization/"
API = "https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o"
OUT = Path("results/experiments/ooi_manual_alignment_20261130")


def main():
    response = requests.get(API, params={"prefix": PREFIX, "maxResults": 1000,
                            "fields": "items(name,size,generation,md5Hash),nextPageToken"}, timeout=30)
    response.raise_for_status()
    catalog = response.json()
    if catalog.get("nextPageToken"):
        raise ValueError("Incomplete catalog")
    files = sorted(catalog["items"], key=lambda x: x["name"])
    label = next(x for x in files if "/annotations/batch1/annotated_calls_south_" in x["name"])
    stamp = Path(label["name"]).stem.removeprefix("annotated_calls_south_")
    # NOAA distributes denoised SNR products; use the published peak-index
    # file from the companion repository rather than re-threshold those maps.
    commit = "8307e512b47a568860700616d34daa7462221e18"
    utc_stamp = stamp[:11]+stamp[11:].replace("_",":")
    peak_url = ("https://raw.githubusercontent.com/Ocean-Data-Lab/Goestchel_JASA_2025b/"
                +commit+"/data/detections/peaks_indexes_tp_South_"+utc_stamp+"_ipi3_th_5.nc")
    peak_response = requests.get(peak_url,timeout=45)
    peak_response.raise_for_status()
    pick = dict(url=peak_url,sha256=hashlib.sha256(peak_response.content).hexdigest())
    OUT.mkdir(parents=True, exist_ok=False)
    protocol = Path("progress_reports/142-OOI_ANNOTATED_CALL_PREFLIGHT.md").read_bytes()
    (OUT/"protocol.original.md").write_bytes(protocol)
    (OUT/"manifest.json").write_text(json.dumps(dict(files=files, selected=[label,pick],
        protocol_sha256=hashlib.sha256(protocol).hexdigest(), runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
    def fetch(item):
        import base64
        res = requests.get("https://storage.googleapis.com/noaa-passive-bioacoustic/"+item["name"],
                           params={"generation":item["generation"]},timeout=60)
        res.raise_for_status()
        if base64.b64encode(hashlib.md5(res.content).digest()).decode()!=item["md5Hash"]:
            raise ValueError("Object checksum mismatch")
        return res.content
    annotations = list(csv.DictReader(io.StringIO(fetch(label).decode("utf-8-sig"))))
    results = []
    with h5py.File(io.BytesIO(peak_response.content),"r") as f:
        utc = f.attrs["fileBeginTimeUTC"].decode()
        if utc.replace(":","_")!=stamp or f.attrs["cablename"].decode().lower()!="south":
            raise ValueError("Wrong cable or timestamp")
        fs = f.attrs["fs"].item()
        dx = f.attrs["dx"].item()*int(f.attrs["selected_channels"][2])
        start = f.attrs["selected_channels_m"][0]
        duration = f.attrs["data_shape"][1]/fs
        for kind in ("HF","LF"):
            space,time = f["peaks_indexes_tp_"+kind][:]
            tree = cKDTree(np.column_stack(((start+dx*space)/10,time/fs/.25)))
            tracks = {}
            for row in annotations:
                if row["call_type"]==kind:
                    tracks.setdefault(row["call_id"],[]).append([float(row["dist"]),float(row["time"])])
            for key, coords in tracks.items():
                pos, t = np.asarray(coords).T
                if np.any((t<0)|(t>=duration)):
                    raise ValueError("Label outside score grid")
                def fraction(times):
                    distance,_ = tree.query(np.column_stack((pos/10,times/.25)),p=np.inf)
                    return float(np.mean(distance<=1))
                results.append(dict(kind=kind,call_id=key,n=len(t),fraction=fraction(t),
                                    shifted=fraction((t+10)%duration)))
    (OUT/"results.json").write_text(json.dumps(dict(utc=utc,duration_s=float(duration),tracks=results),indent=2))


if __name__=="__main__":
    main()
