"""Compute nominal annotated exposure without reading signal samples."""
from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path("results/experiments")
CATALOG = ROOT/"ooi_manual_alignment_20261130/manifest.json"
OUT = ROOT/"subsea_annotation_exposure_20261201"
REPORT = Path("progress_reports/149-SUBSEA_DETECTION_CORPUS_BUDGET.md")
LABEL = re.compile(r"/annotations/batch(\d+)/annotated_calls_(north|south)_(\d{4}-\d\d-\d\d_\d\d_\d\d_\d\d)\.csv$")
MAP = re.compile(r"/detections/batch_(\d+)/Denoised_SNR_(North|South)_(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)\.nc$")


def duration(starts):
    end, total = None, timedelta()
    for start in sorted(set(starts)):
        stop = start+timedelta(seconds=70)
        total += stop-max(end,start) if end is not None and end>start else stop-start
        end = stop
    return total.total_seconds()


def key(match, fmt):
    batch, cable, stamp = match.groups()
    return int(batch), cable.lower(), datetime.strptime(stamp,fmt)


def main():
    catalog = CATALOG.read_bytes()
    labels, maps = set(), set()
    for row in json.loads(catalog)["files"]:
        name = row["name"]
        if found := LABEL.search(name):
            labels.add(key(found,"%Y-%m-%d_%H_%M_%S"))
        elif found := MAP.search(name):
            maps.add(key(found,"%Y-%m-%d_%H-%M-%S"))
    if labels != maps or not labels:
        raise ValueError("Annotation and SNR catalogs are not paired")
    starts, cables = defaultdict(list), defaultdict(list)
    for batch,cable,stamp in sorted(labels):
        starts[(batch,cable)].append(stamp)
        cables[cable].append(stamp)
    union = duration([t for _,_,t in labels])
    upper = -math.log(.05)
    result = dict(catalog_sha256=hashlib.sha256(catalog).hexdigest(),
                  pairs=len(labels),nominal_union_seconds=union,
                  dates=sorted({t.date().isoformat() for _,_,t in labels}),
                  by_batch_cable=[dict(batch=b,cable=c,windows=len(t),seconds=duration(t),
                  first=t[0].isoformat(),last=t[-1].isoformat()) for (b,c),t in sorted(starts.items())],
                  seconds_per_cable={c:duration(t) for c,t in sorted(cables.items())},
                  zero_extras_poisson_upper_per_day=upper*86400/union,
                  zero_extras_poisson_days_for_upper_one=upper,
                  revision="No confirmed background; exposure is an optimistic ceiling")
    OUT.mkdir(exist_ok=False)
    protocol = REPORT.read_bytes()
    (OUT/"protocol.original.md").write_bytes(protocol)
    result["protocol_sha256"] = hashlib.sha256(protocol).hexdigest()
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
