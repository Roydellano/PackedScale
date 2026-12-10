"""Repack a uniform scalar archive without changing its reconstructed values."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded
from src.formats.scalar import Layout, _pack, fields, pack_digits
from .checkpoint import ASSETS, storage_report
from .convert_mxq import verify_logits
from .data import cached_windows


def copy_bytes(source, destination, count):
    while count:
        block = source.read(min(count, 8 << 20))
        if not block:
            raise ValueError("truncated archive payload")
        destination.write(block)
        count -= len(block)


def repack_packet(packet, packing):
    previous, books, group, scales, digits, codes = fields(packet)
    if codes is None:
        raise ValueError("repacking requires independent local scale fields")
    target = replace(previous, packing=packing)
    payload = _pack(codes, previous.scale_bits) + pack_digits(digits, target)
    output = replace(packet, payload=payload, scalar={**packet.scalar, "packing": packing})
    loaded = Encoded.from_bytes(output.to_bytes())
    _, new_books, new_group, new_scales, new_digits, new_codes = fields(loaded)
    if group != new_group or any(not np.array_equal(a, b) for a, b in (
            (codes, new_codes), (books, new_books), (scales, new_scales), (digits, new_digits))):
        raise ValueError("repacked numerical fields differ")
    return output


def repack(source, destination, packing):
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    layout = replace(Layout(**manifest["scalar_metadata"]["layout"]), packing=packing)
    sidecar = (source / "scalar-codebooks.bin").read_bytes()
    start = perf_counter()
    counts = 0
    with tempfile.TemporaryDirectory(prefix=".repack-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "archive"
        stage.mkdir()
        for name in (*ASSETS, "scalar-codebooks.bin"):
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        with (source / "weights.bin").open("rb") as old, (stage / "weights.bin").open("wb") as new:
            for item in manifest["tensors"]:
                old.seek(item["offset"])
                item["offset"] = new.tell()
                if item["encoding"] == "raw":
                    copy_bytes(old, new, item["bytes"])
                    continue
                lengths = []
                table = item.get("scalar_table")
                for length in item["parts"]:
                    packet = Encoded.from_bytes(old.read(length))
                    if table:
                        pos = table["offset"]
                        packet = replace(packet, alphabet=sidecar[pos:pos + table["bytes"]])
                    result = repack_packet(packet, packing)
                    if table:
                        result = replace(result, alphabet=b"")
                    output = result.to_bytes()
                    new.write(output)
                    lengths.append(len(output))
                    counts += result.shape[0] * result.shape[1]
                item.update(parts=lengths, bytes=new.tell()-item["offset"])
            payload = new.tell()
        if counts != manifest["quantized_parameters"]:
            raise ValueError("repacking changed quantized coverage")
        manifest.update(conversion_seconds=perf_counter()-start, payload_bytes=payload,
                        payload_bpw=8 * payload / manifest["parameter_count"], repacked_from=str(source))
        manifest["scalar_metadata"].update(layout=vars(layout), nominal_bpw=layout.nominal_bpw)
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    return {"revision": manifest["revision"], "verified_quantized_weights": counts, "packing": packing,
            "seconds": perf_counter()-start, "source": storage_report(source), "converted": storage_report(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--packing", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--verify-windows", type=Path)
    args = parser.parse_args()
    if args.destination.exists() and args.report.is_file():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = repack(args.source, args.destination, args.packing)
        write_json(args.report, report)
    if args.verify_windows:
        windows = cached_windows(args.verify_windows, "wikitext2", report["revision"], 512, 2)
        report["runtime_verification"] = verify_logits(args.source, args.destination, windows, "cuda")
        write_json(args.report, report)


if __name__ == "__main__":
    main()
