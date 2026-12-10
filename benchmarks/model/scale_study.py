"""Measure held-out weight reconstruction across scale tables and ratio scopes."""

import argparse
import math
from pathlib import Path
import re

import numpy as np

from benchmarks.metrics import Reconstruction, write_json
from src.formats.codec import HIERARCHICAL, dequantize, quantize
from src.formats.scales import RATIOS, SCALE_NAMES, fit_codebook, scale_table
from .analyze import select_ratio
from .source import MODEL_ID, REVISION, Snapshot, is_weight, locate, sample


def study(source, args):
    aggregate = {}
    records = []

    def measure(x, codec, scale, learned, ratio, group, label):
        packet = quantize(x, codec, scale=scale, learned=learned, ratio=ratio, ratio_group=group,
                          device=args.device, method=args.method)
        decoded = dequantize(packet)
        metrics = Reconstruction()
        metrics.update(x, decoded)
        total, storage, metadata = aggregate.setdefault(label, [Reconstruction(), 0, 0])
        total.merge(metrics)
        raw = len(packet.to_bytes())
        ratio_bytes = math.ceil(len(x) / group) if packet.per_channel else 0
        extras = raw - len(packet.payload) + ratio_bytes
        aggregate[label][1:] = [storage + raw, metadata + extras]
        return {"nmse": metrics.summary()["nmse"], "serialized_bytes": raw,
                "metadata_bytes": extras, "ratio_index_bytes": ratio_bytes,
                "ratio": ratio if np.isscalar(ratio) else ratio.tolist()}

    for name, tensor in source.tensors.items():
        if not (is_weight(tensor) and re.search(args.match, name)):
            continue
        weights = sample(tensor, args.rows)
        split = (weights.shape[-1] // 80) * 40
        if split < 40:
            continue
        train, validation = weights[:, :split], weights[:, split:]
        learned = fit_codebook(train) if train.any() else scale_table("log8")
        results = {}
        for name_scale in SCALE_NAMES:
            for ratio in RATIOS:
                tag = f"{name_scale}:{ratio:.6g}"
                results[tag] = measure(validation, "mxt-h2", name_scale, learned, ratio, 1, tag)
            for scope, group in (("tensor", 1), ("channel", args.group), ("channel", 1)):
                tag = f"{name_scale}:{scope}:{group}"
                chosen = select_ratio(train, "mxt-h2", scale=name_scale, learned=learned,
                                      scope=scope, group=group, device=args.device)
                results[tag] = measure(validation, "mxt-h2", name_scale, learned, chosen, group, tag)
        for codec in HIERARCHICAL:
            results[codec] = measure(validation, codec, "e4m4", None, 2., 1, codec)
        records.append({"name": name, "rows": len(weights), "training_columns": train.shape[1], "measurements": results})
    if not records:
        raise ValueError("no matrices matched the study")
    return {"records": records, "aggregate": {key: {**m.summary(), "sample_serialized_bpw": 8 * n / m.count,
            "sample_metadata_bpw": 8 * meta / m.count} for key, (m, n, meta) in aggregate.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match", default=r"language_model\.(?:embed_tokens|layers\.(?:0|3|15|31)\.)")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("fast", "exact"), default="fast")
    args = parser.parse_args()
    if args.rows < 2 or args.group < 2:
        parser.error("at least two rows and a group size greater than one are required")
    with Snapshot(locate(args.model, args.revision)) as source:
        result = study(source, args)
    write_json(args.output, {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, **result})


if __name__ == "__main__":
    main()
