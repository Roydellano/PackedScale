"""Fit V0.6 vector codebooks on representative rows of the pinned model."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import _blocks, quantize
from src.formats.quinary import quinary_fields
from src.formats.scales import decode_scales
from src.quantization.vector_books import fit_vector_book
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, locate, sample

STRATEGIES = ("legacy", "frequency", "distortion", "structured", "float")


def load_diagonal(path):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files if not key.startswith("__")}


def _examples(tensor, name, diagonal, count, rng, limit):
    data = sample(tensor, count)
    weights = np.broadcast_to(diagonal.get(name, np.ones(data.shape[1])), data.shape)
    initial = quantize(data, "mxq-2.6", importance=weights, method="fast")
    blocks = len(data) * math.ceil(data.shape[1] / 40)
    scales = decode_scales(quinary_fields(initial, blocks)[1], initial.scale)
    values = _blocks(data, 40) / np.where(scales > 0, scales, 1.)[:, None]
    w = _blocks(weights, 40) * scales[:, None]**2
    values, w = values.reshape(-1, 5), w.reshape(-1, 5)
    select = np.flatnonzero(w.sum(1) > 0)
    if not len(select):
        return None
    if len(select) > limit:
        select = rng.choice(select, limit, replace=False)
    w = w[select]
    return values[select].astype(np.float32), (w / w.mean()).astype(np.float32)


def fit(source, args, diagonal):
    rng = np.random.default_rng(args.seed)
    groups = defaultdict(list)
    local = {}
    count = 0
    for name, tensor in source.tensors.items():
        if not is_weight(tensor) or not re.search(args.match, name):
            continue
        data = _examples(tensor, name, diagonal, args.rows, rng, args.per_tensor)
        if data is None:
            continue
        count += 1
        groups["default"].append(data)
        if args.scope == "family":
            groups[category(name)].append(data)
        elif args.scope == "tensor":
            local[name] = data
    if not count:
        raise ValueError("the training selection contains no nonzero matrices")
    records = {}

    def encode(v, w, key):
        rng = np.random.default_rng(args.seed)
        if len(v) > args.capacity:
            choice = rng.choice(len(v), args.capacity, replace=False)
            v, w = v[choice], w[choice]
        vectors = fit_vector_book(v, w, strategy=args.strategy, seed=args.seed, limit=args.distortion_rows)
        records[key] = {"values": vectors.tolist(), "dtype": vectors.dtype.str,
                        "training_vectors": len(v), "bytes": vectors.nbytes}

    for key, pairs in groups.items():
        v, w = [np.concatenate(pieces) for pieces in zip(*pairs)]
        encode(v, w, key)
    for key, (v, w) in local.items():
        encode(v, w, key)
    return count, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--scope", choices=("model", "family", "tensor"), default="model")
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--match", default=".")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--per-tensor", type=int, default=1024)
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--distortion-rows", type=int, default=768)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--diagonal", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.per_tensor, args.capacity, args.distortion_rows) < 1:
        parser.error("training bounds must be positive")
    start = perf_counter()
    with Snapshot(locate(args.model, args.revision)) as model:
        count, books = fit(model, args, load_diagonal(args.diagonal))
    write_json(args.output, {"settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                            "revision": args.revision, "source_matrices": count, "seconds": perf_counter() - start, "books": books})
    print(f"Fit {len(books)} {args.strategy} books using {count} Qwen matrices", flush=True)


if __name__ == "__main__":
    main()
