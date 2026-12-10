"""Measure systematic signed reconstruction error in V0.7.1 archive samples."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from benchmarks.metrics import write_json
from benchmarks.model.source import Snapshot, layer_index
from src.formats.codec import Encoded, bf16_bits, dequantize


LABELS = ("i2-zero-2", "i2-learned-tensor-asymmetric", "i2-g20-s4-r4", "q5-6x14-g24-s6")
LAYERS = (0, 1, 2, 3, 7, 15, 23, 31)
CATEGORIES = {"mlp", "linear-attention", "full-attention"}
METRICS = ("signed_mean_error_over_rms", "rms_row_mean_error_over_rms", "nmse")


def measure(archive, source):
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    dictionaries = (archive / "scalar-codebooks.bin").read_bytes()
    details = []
    groups = defaultdict(list)
    with (archive / "weights.bin").open("rb") as stream:
        for entry in manifest["tensors"]:
            name = entry["name"]
            category = entry["category"]
            if category not in CATEGORIES or layer_index(name) not in LAYERS or "parts" not in entry:
                continue
            stream.seek(entry["offset"])
            part = Encoded.from_bytes(stream.read(entry["parts"][0]))
            dictionary = entry["scalar_table"]
            offset, length = dictionary["offset"], dictionary["bytes"]
            part = replace(part, alphabet=dictionaries[offset:offset + length])
            rows = np.linspace(0, part.shape[0] - 1, min(16, part.shape[0]), dtype=int)
            tensor = source.tensors[name]
            original = np.stack([tensor[int(i):int(i) + 1].float().numpy().ravel() for i in rows]).astype(np.float64)
            bits = bf16_bits(dequantize(part, dtype=np.float32)[rows])
            reconstructed = (bits.astype(np.uint32) << 16).view(np.float32)
            error = reconstructed - original
            rms = np.sqrt(np.mean(original ** 2))
            if not rms:
                continue
            values = (error.mean() / rms, np.sqrt(np.mean(error.mean(axis=1) ** 2)) / rms,
                      np.mean(error ** 2) / rms ** 2)
            groups[category].append(values)
            details.append({"tensor": name, "category": category, "rows": rows.tolist(),
                            **dict(zip(METRICS, map(float, values), strict=True))})
    medians = {category: {"tensors": len(values), **dict(zip(
        METRICS, np.median(values, axis=0).tolist(), strict=True
    ))} for category, values in groups.items()}
    return {"revision": manifest["revision"], "median_by_category": medians, "tensors": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("results/v071/reconstruction-bias.json"))
    args = parser.parse_args()
    with Snapshot(args.model) as source:
        measurements = {label: measure(args.checkpoints / f"v071-{label}", source) for label in LABELS}
    write_json(args.output, {"sample": "up to 16 evenly spaced rows from the first part of each tensor",
                             "layers": LAYERS, "results": measurements})


if __name__ == "__main__":
    main()
