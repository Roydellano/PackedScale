"""Screen vector dimensions with frequency dictionaries and a bounded search."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from benchmarks.metrics import write_json
from src.formats.codec import _blocks
from src.formats.scales import nearest, scale_table
from .source import MODEL_ID, REVISION, Snapshot, is_weight, locate, sample
from .vector_books import load_diagonal

DIMENSIONS = {2: 3, 3: 5, 4: 7, 5: 9, 8: 14}
TABLE = scale_table("e4m4")


def lanes(x, importance, dim):
    width = 40 // dim * dim
    blocks = _blocks(x, width).reshape(-1, width // dim, dim)
    weights = _blocks(np.broadcast_to(importance, x.shape), width).reshape(blocks.shape)
    return blocks, weights


def initial_scale(x, w):
    rms = np.sqrt(np.sum(w*x*x, axis=(1, 2)) / np.maximum(w.sum(axis=(1, 2)), 1e-24))
    return TABLE[nearest(rms, TABLE)]


def fit(source, importance, dim, bits, rng):
    counts = np.zeros(5**dim)
    powers = 5**np.arange(dim)
    matrices = 0
    for name, tensor in source.tensors.items():
        if not is_weight(tensor):
            continue
        x = sample(tensor, 8)
        x, w = lanes(x, importance.get(name, 1.), dim)
        scale = initial_scale(x, w)
        x = x / np.maximum(scale[:, None, None], 1.e-24)
        symbols = (2 + np.sign(x) * ((np.abs(x) > .5).astype(np.int8) + (np.abs(x) > 1.5))).reshape(-1, dim)
        weights = (w*scale[:, None, None]**2).sum(-1).ravel()
        ids = rng.choice(len(weights), min(len(weights), 256), replace=False)
        observed = symbols[ids].astype(np.int64) @ powers
        weights = weights[ids]
        if weights.sum() == 0:
            continue
        np.add.at(counts, observed, weights / weights.sum())
        matrices += 1
    zero = 2 * powers.sum()
    observed = np.flatnonzero(counts)
    ranked = observed[np.argsort(-counts[observed], kind="stable")]
    chosen = np.concatenate(([zero], ranked[ranked != zero][:2**bits-1]))
    return ((chosen[:, None] // powers % 5)-2).astype(np.int8), matrices


def search(x, w, scale, book, tree):
    target = x / np.maximum(scale[:, None, None], 1e-24)
    _, ids = tree.query(target, k=min(8, len(book)))
    if len(book) == 1:
        ids = ids[..., None]
    ids = np.concatenate((ids, np.zeros((*ids.shape[:-1], 1), dtype=np.int64)), axis=-1)
    vectors = book[ids]
    error = (x[:, :, None, :] - scale[:, None, None, None] * vectors)**2 * w[:, :, None, :]
    selected = np.take_along_axis(ids, error.sum(-1).argmin(-1)[..., None], axis=-1)[..., 0]
    return selected, (w*(x-scale[:, None, None]*book[selected])**2).sum(axis=(1, 2))


def evaluate(source, importance, dim, book, rng):
    tree = cKDTree(book)
    error = energy = 0.
    counts = np.zeros(len(book), dtype=np.int64)
    started = perf_counter()
    tensors = 0
    for name, tensor in source.tensors.items():
        if not is_weight(tensor):
            continue
        rows, *_ = tensor.get_shape()
        available = np.setdiff1d(np.arange(rows), np.linspace(0, rows - 1, min(rows, 8), dtype=int))
        if not len(available):
            continue
        ids = rng.choice(available, min(len(available), 4), replace=False)
        data = np.stack([tensor[int(i):int(i)+1].float().numpy().reshape(-1) for i in ids])
        x, w = lanes(data, importance.get(name, 1.), dim)
        scale = initial_scale(x, w)
        indices, loss = search(x, w, scale, book, tree)
        for factor in (.55, .75, 1.3):
            proposal, residual = search(x, w, TABLE[nearest(scale*factor, TABLE)], book, tree)
            accept = residual < loss
            indices[accept] = proposal[accept]
            loss[accept] = residual[accept]
        error += loss.sum()
        energy += (w*x*x).sum()
        counts += np.bincount(indices.ravel(), minlength=len(book))
        tensors += 1
    return {"weighted_nmse": float(error/energy), "tensors": tensors,
            "observed_dictionary_entries": len(book), "used_entries": int(np.count_nonzero(counts)),
            "used_dictionary_bytes": book.nbytes, "seconds": perf_counter()-started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--diagonal", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    diagonal = load_diagonal(args.diagonal)
    results = {}
    with Snapshot(locate(args.model, args.revision)) as source:
        for dim, bits in DIMENSIONS.items():
            start = perf_counter()
            book, trained = fit(source, diagonal, dim, bits, np.random.default_rng(args.seed))
            training_seconds = perf_counter()-start
            result = evaluate(source, diagonal, dim, book, np.random.default_rng(args.seed))
            width = 40 // dim * dim
            results[str(dim)] = {**result, "index_bits": bits, "weight_bits": bits/dim, "scale_width": width,
                                 "payload_bpw_before_alignment": bits/dim+8/width,
                                 "corpus": "disjoint sampled Qwen weight rows", "training_tensors": trained,
                                 "fit_seconds": training_seconds, "index_counts_capacity": 2**bits}
            print(dim, results[str(dim)], flush=True)
    write_json(args.output, {"revision": args.revision, "seed": args.seed, "results": results})


if __name__ == "__main__":
    main()
