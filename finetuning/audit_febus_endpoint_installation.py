"""Compare reversible delivery of the two frozen report-126 installations."""
import argparse
import io
from pathlib import Path
import tarfile

from compression import feasibility_installation_envelope as fie
from finetuning.run_febus_daspack_benchmark import identity, MATURE, read, ROOT, verify, write_json


BASE = ROOT/"results/experiments"
ORCAS = BASE/"febus_orcas_benchmark_20261124"
OUT = BASE/"febus_vq_orcas_installation_envelope_20261124"
REPORT = ROOT/"progress_reports/129-FEBUS_VQ_ORCAS_INSTALLATION_ENVELOPE.md"


def archive(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, path in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mode = 0o644
            with path.open("rb") as src:
                tar.addfile(info, src)
    return buf.getvalue()


def compare_tar(payload, files):
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tar:
        names = []
        for info in tar:
            names.append(info.name)
            if not info.isfile() or info.name not in files:
                raise ValueError("Unexpected installation member")
            with tar.extractfile(info) as restored, files[info.name].open("rb") as source:
                while True:
                    block = source.read(1024*1024)
                    if restored.read(1024*1024) != block:
                        raise ValueError(f"Installation member differs: {info.name}")
                    if not block:
                        break
        if names != sorted(files):
            raise ValueError("Installation member order or coverage differs")


def installation(path, files, original, reader_bytes):
    tar = archive(files)
    envelope = fie.pack(tar)
    tar_size = len(tar)
    del tar
    path.write_bytes(envelope)
    del envelope
    compare_tar(fie.unpack(path.read_bytes()), files)
    size = path.stat().st_size
    return dict(original_bytes=original, tar_bytes=tar_size, envelope=identity(path),
                reader_bytes=reader_bytes, members=len(files), chosen_bytes=min(original, size+reader_bytes),
                use_envelope=size+reader_bytes < original)


def main(out):
    o = read(ORCAS/"results.json")
    verify(ORCAS/"results.json", read(ORCAS/"completion_audit.json")["results"])
    v = o["vq"]["rate"]
    verify(MATURE/"results.json", o["vq"]["identity"])
    manifest = MATURE.parent.parent/"manifest.json"
    snapshot = manifest.parent/"code_snapshot"
    known = read(manifest)["source_and_input_sha256"]
    files = {"mature/endpoint/"+n: MATURE/n for n in ("receiver.pt", "decoder_contract.json", "registry.zlib")}
    contract = read(MATURE/"decoder_contract.json")
    for n, key in (("receiver.pt", "model_sha256"), ("registry.zlib", "registry_sha256")):
        if identity(MATURE/n)["sha256"] != contract[key]:
            raise ValueError(f"Frozen VQ component changed: {n}")
    source_paths = sorted(p for p in snapshot.rglob("*") if p.is_file())
    for path in source_paths:
        relative = path.relative_to(snapshot)
        matches = [known[str(ROOT/relative)]] if str(ROOT/relative) in known else []
        if not matches and relative.parts[:2] == ("vendor", "vqvae"):
            suffix = "/vqvae/"+str(Path(*relative.parts[2:]))
            matches = [h for n, h in known.items()
                       if n.endswith(suffix) and not Path(n).is_relative_to(ROOT)]
        if identity(path)["sha256"] not in matches:
            raise ValueError(f"Source did not match manifest: {relative}")
        files["code_snapshot/"+str(relative)] = path
    orcas_files = {n: ORCAS/"installation"/n for n in o["installation"]}
    for n, item in o["installation"].items():
        verify(orcas_files[n], item)
    sizes = {"vq": v["installed_shared_bytes"], "orc1": sum(x["bytes"] for x in o["installation"].values())}
    pairs = {"vq": files, "orc1": orcas_files}
    for label, sources in pairs.items():
        if sum(p.stat().st_size for p in sources.values()) != sizes[label]:
            raise ValueError(f"Frozen installation ledger differs: {label}")
    reader = Path(fie.__file__)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.original.md").write_bytes(REPORT.read_bytes())
    (out/reader.name).write_bytes(reader.read_bytes())
    write_json(out/"protocol.json", dict(
        report=identity(out/"protocol.original.md"), code=identity(Path(__file__)), manifest=identity(manifest),
        reader=identity(reader), preset=fie.PRESET, orcas_results=identity(ORCAS/"results.json"),
        vq_results=o["vq"]["identity"],
        members={k: {n: identity(p) for n, p in x.items()} for k, x in pairs.items()}))
    write_json(out/"protocol.freeze.json", identity(out/"protocol.json"))
    records = {k: installation(out/f"{k}.fie1", x, sizes[k], reader.stat().st_size)
               for k, x in pairs.items()}
    result = {
        "protocol": identity(out/"protocol.json"), "cells": o["cells"], "installations": records,
        "vq_panel_bytes": records["vq"]["chosen_bytes"]+v["shared_model"]["bytes"],
        "orc1_panel_bytes": {p["k"]: records["orc1"]["chosen_bytes"]+p["bytes"] for p in o["orcas"]},
        "waveforms_read": 0, "updates": 0,
    }
    high = next(p for p in o["orcas"] if p["k"] == 256)
    delta = high["bpc"]-v["shared_model"]["bpc"]
    result["crossing_k256_cells"] = {name: 8*(x["vq"]-x["orc1"])/delta
                                    for name, x in (("original", sizes),
                                                    ("enveloped", {k: r["chosen_bytes"] for k, r in records.items()}))}
    write_json(out/"results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
