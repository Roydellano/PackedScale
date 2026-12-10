"""Export adapted H2 rows as a standalone archive without re-encoding neighbors."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import ADAPTIVE_FORMAT, VECTOR_FORMAT, Encoded, statistics
from .checkpoint import ASSETS


def _h2_rows(packet, first, end):
    rows, cols = packet.shape
    stride = 10 * math.ceil(cols / 40)
    if packet.format != "mxt-h2" or packet.per_channel or len(packet.payload) != rows * stride:
        raise ValueError("overlay requires a tensor-ratio H2 packet with complete rows")
    return replace(packet, shape=(end - first, cols), payload=packet.payload[first * stride:end * stride])


def _rewrite_tensor(infile, outfile, entry, replacement, indices):
    width = math.prod(entry["shape"][1:])
    if replacement.shape != (len(indices), width) or entry["encoding"] != "mxt-h2":
        raise ValueError("replacement shape or codec differs from the archived tensor")
    if not len(indices) or indices[0] < 0 or indices[-1] >= entry["shape"][0] or (np.diff(indices) <= 0).any():
        raise ValueError("replacement indices must be sorted, unique, and in bounds")
    parts = []
    replaced = first = 0
    for length in entry["parts"]:
        data = infile.read(length)
        original = Encoded.from_bytes(data)
        end = first + original.shape[0]
        stop = int(np.searchsorted(indices, end))
        if replaced == stop:
            outfile.write(data)
            parts.append(length)
        else:
            cursor = 0
            while replaced < stop:
                row = int(indices[replaced]) - first
                if cursor < row:
                    data = _h2_rows(original, cursor, row).to_bytes()
                    outfile.write(data)
                    parts.append(len(data))
                last = replaced + 1
                while last < stop and indices[last] == indices[last - 1] + 1:
                    last += 1
                data = _h2_rows(replacement, replaced, last).to_bytes()
                outfile.write(data)
                parts.append(len(data))
                cursor = row + last - replaced
                replaced = last
            if cursor < original.shape[0]:
                data = _h2_rows(original, cursor, original.shape[0]).to_bytes()
                outfile.write(data)
                parts.append(len(data))
        first = end
    if replaced != len(indices) or first != entry["shape"][0]:
        raise ValueError("replacement rows or archive panels were incomplete")
    return parts


def _whole_tensor(source, target, entry, packets, usage, base):
    rows, width = entry["shape"][0], math.prod(entry["shape"][1:])
    if sum(packet.shape[0] for packet in packets) != rows or any(
            packet.shape[1:] != (width,) or packet.format != entry["encoding"] for packet in packets):
        raise ValueError("replacement packets must cover the entire tensor using its original codec")
    field = {ADAPTIVE_FORMAT: "mode_counts", VECTOR_FORMAT: "vector_counts"}.get(entry["encoding"])
    dictionary = b""
    if "vector_table" in entry:
        reference = entry["vector_table"]
        with (base / "codebooks.bin").open("rb") as books:
            books.seek(reference["offset"])
            dictionary = books.read(reference["bytes"])
        if len(dictionary) != reference["bytes"] or any(packet.vectors != dictionary for packet in packets):
            raise ValueError("whole-tensor overlay must preserve the archived dictionary")
    alphabet = b""
    if "scalar_table" in entry:
        reference = entry["scalar_table"]
        with (base / "scalar-codebooks.bin").open("rb") as books:
            books.seek(reference["offset"])
            alphabet = books.read(reference["bytes"])
        if len(alphabet) != reference["bytes"] or any(packet.alphabet != alphabet for packet in packets):
            raise ValueError("whole-tensor overlay must preserve the scalar dictionary")
    if field in usage:
        for length in entry["parts"]:
            old = Encoded.from_bytes(source.read(length))
            usage[field] -= np.asarray(statistics(replace(old, vectors=dictionary) if dictionary else old)[field])
    parts = []
    for packet in packets:
        if field in usage:
            usage[field] += np.asarray(statistics(packet)[field])
        if dictionary:
            packet = replace(packet, vectors=b"")
        if alphabet:
            packet = replace(packet, alphabet=b"")
        data = packet.to_bytes()
        target.write(data)
        parts.append(len(data))
    return parts


def overlay(base, destination, replacements, *, whole_tensors=None):
    base, destination = Path(base), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    original = json.loads((base / "manifest.json").read_text())
    names = {entry["name"] for entry in original["tensors"]}
    whole_tensors = whole_tensors or {}
    changed = set(replacements) | set(whole_tensors)
    if not changed or changed - names or set(replacements) & set(whole_tensors):
        raise ValueError("every replacement must name an archived tensor")
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    newly_quantized = 0
    usage = {key: np.asarray(original[key], dtype=np.int64) for key in ("vector_counts", "mode_counts")
             if key in original}
    with tempfile.TemporaryDirectory(prefix=".overlay-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "archive"
        stage.mkdir()
        for name in (*ASSETS, "codebooks.bin", "scalar-codebooks.bin"):
            if (base / name).is_file():
                shutil.copyfile(base / name, stage / name)
        entries = []
        with (base / "weights.bin").open("rb") as source, (stage / "weights.bin").open("wb") as target:
            for entry in original["tensors"]:
                source.seek(entry["offset"])
                offset = target.tell()
                item = {**entry, "offset": offset}
                if entry["name"] in whole_tensors:
                    packets, objective = whole_tensors[entry["name"]]
                    item["parts"] = _whole_tensor(source, target, entry, packets, usage, base)
                    item.update({"objective": objective, "adapted_rows": entry["shape"][0]})
                elif entry["name"] in replacements:
                    packet, indices, objective = replacements[entry["name"]]
                    if entry["encoding"] == "raw":
                        rows, width = entry["shape"][0], math.prod(entry["shape"][1:])
                        if packet.shape != (rows, width) or tuple(indices) != tuple(range(rows)):
                            raise ValueError("a progressive precision step must replace an entire raw tensor")
                        data = _h2_rows(packet, 0, rows).to_bytes()
                        target.write(data)
                        item.update({"encoding": "mxt-h2", "parts": [len(data)], "ratio": packet.ratio})
                        item.pop("reason", None)
                        newly_quantized += rows * width
                    else:
                        item["parts"] = _rewrite_tensor(source, target, entry, packet, np.asarray(indices, dtype=int))
                    item.update({"objective": objective, "adapted_rows": len(indices)})
                else:
                    remaining = entry["bytes"]
                    while remaining:
                        data = source.read(min(remaining, 8 * 1024 * 1024))
                        if not data:
                            raise ValueError("truncated base archive")
                        target.write(data)
                        remaining -= len(data)
                item["bytes"] = target.tell() - offset
                entries.append(item)
            size = target.tell()
        quantized = original["quantized_parameters"] + newly_quantized
        manifest = {**original, **{key: value.tolist() for key, value in usage.items()},
                    "tensors": entries, "objective": "whole-tensor-overlay" if whole_tensors else "row-overlay",
                    "payload_bytes": size,
                    "payload_bpw": 8 * size / original["parameter_count"], "base_archive": str(base),
                    "format": "progressive-h2" if newly_quantized else original["format"],
                    "quantized_parameters": quantized, "quantized_coverage": quantized / original["parameter_count"],
                    "overlay_seconds": perf_counter() - start}
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, action="append")
    parser.add_argument("--stage", choices=("scale", "latent", "distill", "hessian"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replacements = {}
    for path in args.run:
        result = json.loads((path / "results.json").read_text())
        projection = result["settings"]["projection"] + ".weight"
        if projection in replacements:
            parser.error(f"duplicate projection replacement {projection}")
        packet = Encoded.from_bytes((path / f"{args.stage}.mxw").read_bytes())
        replacements[projection] = (packet, result["rows"], f"projection-{args.stage}")
    result = overlay(args.base, args.output, replacements)
    print(f"{result['payload_bpw']:.6f} payload BPW after adapting {len(replacements)} projections")


if __name__ == "__main__":
    main()
