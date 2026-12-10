"""Fit and screen vector microscaling dictionaries on disjoint Qwen rows."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize, quantize
from src.formats.vector_scalar import FORMAT, VectorLayout, encode, fields, read_books
from src.quantization.vector_scalar import assign, fit_book
from .checkpoint import pack, storage_report
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, sample
from .v071 import CALIBRATION, supported_weight_sample
from .vector_books import load_diagonal


PRESETS = {
    "d4-i7": (VectorLayout(4, 32, (7,), dtype="i1"), "learned"),
    "d5-i9": (VectorLayout(5, 40, (9,), dtype="i1"), "learned"),
    "d5-f9": (VectorLayout(5, 40, (9,)), "learned"),
    "d5-f9-g30s6": (VectorLayout(5, 30, (9,), scale_bits=6), "learned"),
    "d5-f9-bias": (VectorLayout(5, 40, (9,)), "bias"),
    "d5-i9-signed": (VectorLayout(5, 40, (9,), dtype="i1"), "symmetric"),
    "d6-f11": (VectorLayout(6, 48, (11,)), "learned"),
    "d8-i14": (VectorLayout(8, 32, (14,), dtype="i1"), "learned"),
    "d8-f15": (VectorLayout(8, 64, (15,)), "learned"),
    "d8-i14-lattice": (VectorLayout(8, 32, (14,), dtype="i1"), "lattice"),
    "d8-i7x7-product": (VectorLayout(8, 32, (7, 7), mode="product", dtype="i1"), "learned"),
    "d8-f7x7-add": (VectorLayout(8, 32, (7, 7), mode="additive"), "learned"),
    "d8-f8x8-add": (VectorLayout(8, 48, (8, 8), mode="additive"), "learned"),
}


def training_rows(source, diagonal, rng):
    pieces = []
    for name, tensor in source.tensors.items():
        if not is_weight(tensor):
            continue
        x = sample(tensor, 6)
        width = x.shape[1]
        if width < 240:
            continue
        phase = int(rng.integers(width - 239))
        windows = x[:, phase:phase+240]
        w = diagonal.get(name, np.ones(width))[phase:phase+240]
        pieces.append((windows, np.broadcast_to(w, windows.shape)))
    return tuple(np.concatenate([piece[i] for piece in pieces]).astype(np.float32) for i in range(2))


def make_bank(layout, strategy, data, args):
    import torch

    x, w = data
    fit_importance = w if args.objective == "diagonal" else np.ones_like(w)
    norms = np.sqrt(np.sum(x*x*fit_importance, axis=1) / np.maximum(fit_importance.sum(1), 1e-20))
    valid = norms > 0
    x = ((x[valid] / norms[valid, None]).reshape(-1, layout.dimension)).clip(-7.5, 7.5)
    w = fit_importance[valid].reshape(x.shape)
    populations = np.repeat(np.arange(np.count_nonzero(valid)), 240 // layout.dimension)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(x), min(len(x), max(args.training, 1 << max(layout.widths))), replace=False)
    x, w, populations = x[chosen], w[chosen], populations[chosen]
    if strategy == "lattice":
        # An even-coordinate-sum integer lattice, ranked by squared Euclidean norm.
        a = rng.integers(-3, 4, size=(160000, layout.dimension), dtype=np.int8)
        a = np.unique(a[a.sum(1) % 2 == 0], axis=0)
        order = np.argsort(np.sum(a*a, axis=1), kind="stable")
        return [a[order[:1 << layout.widths[0]]].astype(np.float32) * .625]
    books = []
    part = layout.part_dimension
    residual = x
    iters = args.iterations if max(layout.widths) <= 11 else min(1, args.iterations)
    for i, bits in enumerate(layout.widths):
        band = slice(i * part, (i+1) * part) if layout.mode == "product" else slice(None)
        target, importance = residual[:, band], w[:, band]
        book = fit_book(target, importance, 1 << bits, device=args.device, seed=args.seed + i,
                        iterations=iters, integer=layout.dtype == "i1", symmetric=strategy == "symmetric",
                        bias=.5 if strategy == "bias" else 0., populations=populations)
        books.append(book)
        if layout.mode == "additive":
            tensor, weight, table = [torch.as_tensor(a, device=args.device) for a in (target, importance, book)]
            _, reconstructed = assign(tensor, weight, [table], "flat")
            residual = target - reconstructed.cpu().numpy()
    return books


def bench(source, diagonal, banks, args, frequency):
    rng = np.random.default_rng(args.seed + 1)
    groups = defaultdict(list)
    for name, tensor in source.tensors.items():
        if is_weight(tensor) and math.prod(tensor.get_shape()[1:]) >= 480:
            groups[category(name)].append(name)
    picked = {name for names in groups.values()
              for name in rng.choice(names, min(args.per_family, len(names)), replace=False)}
    records = []
    totals = defaultdict(lambda: defaultdict(float))
    usage = {}
    for name in sorted(picked):
        positions, x = supported_weight_sample(source.tensors[name], 6, 3, rng)
        if x is None:
            continue
        offset = int(rng.integers(x.shape[1] - 479))
        diagonal_row = diagonal.get(name, np.ones(x.shape[1], dtype=np.float32))[offset:offset+480]
        x = x[:, offset:offset+480]
        for label in ("frequency", *banks):
            start = perf_counter()
            if label == "frequency":
                packet = quantize(x, "mxt2-h2-cb", importance=diagonal_row, vector_book=frequency,
                                  method="fast", device=args.device, ratio=2.)
            else:
                layout, _ = PRESETS[label]
                norm = (float(np.sqrt(np.average(x*x, weights=np.broadcast_to(diagonal_row, x.shape))))
                        if layout.scale_bits < 8 else 1.)
                packet = encode(x, layout, banks[label], importance=diagonal_row, device=args.device,
                                normalization=norm or 1.)
            stored = Encoded.from_bytes(packet.to_bytes())
            elapsed = perf_counter() - start
            delta = dequantize(stored) - x
            rms = float(np.mean(x**2)**.5)
            rms_row = float(np.mean(delta.mean(1)**2)**.5)
            row = {"tensor": name, "label": label, "category": category(name), "rows": positions.tolist(),
                   "first_column": offset, "weight_count": x.size, "body_bytes": len(packet.payload),
                   "error": float(np.sum(delta**2)), "energy": float(np.sum(x**2)),
                   "weighted_error": float(np.sum(delta**2 * diagonal_row)),
                   "weighted_energy": float(np.sum(x**2 * diagonal_row)), "signed_error_over_rms": float(delta.mean()/rms),
                   "channel_bias_over_rms": rms_row / rms, "seconds": elapsed}
            records.append(row)
            for field in ("error", "energy", "weighted_error", "weighted_energy", "weight_count", "body_bytes", "seconds"):
                totals[label][field] += row[field]
            if label != "frequency":
                _, _, codes, books = fields(stored)
                tally = usage.setdefault(label, [np.zeros(len(b), dtype=np.int64) for b in books])
                for i, code in enumerate(codes):
                    tally[i] += np.bincount(code, minlength=len(tally[i]))
                d = layout.dimension
                # This cohort is aligned to every tested vector dimension.
                e = delta.reshape(-1, d)
                totals[label]["off_diagonal_covariance"] += float(np.linalg.norm(
                    np.cov(e.T) - np.diag(np.var(e, axis=0, ddof=1))))
    for label, metrics in totals.items():
        metrics["weighted_nmse"] = metrics["weighted_error"] / metrics["weighted_energy"]
        metrics["nmse"] = metrics["error"] / metrics["energy"]
        metrics["sample_body_bpw"] = 8 * metrics["body_bytes"] / metrics["weight_count"]
        chosen = [r for r in records if r["label"] == label]
        for key in ("signed_error_over_rms", "channel_bias_over_rms"):
            metrics[key] = float(np.median([r[key] for r in chosen]))
        if label in usage:
            metrics["mean_residual_covariance_off_diagonal_norm"] = metrics.pop("off_diagonal_covariance") / len(chosen)
            metrics["books"] = []
            for tally in usage[label]:
                p = tally[tally > 0] / tally.sum()
                metrics["books"].append({"used": len(p), "capacity": len(tally),
                                         "entropy_bits": float(-p @ np.log2(p))})
            metrics["dictionary_bytes"] = sum(b.nbytes // (4 // np.dtype(PRESETS[label][0].dtype).itemsize)
                                              for b in banks[label])
    return {"aggregate": totals, "tensors": records}


def search_audit(data, banks, args):
    import torch

    layout = PRESETS["d8-f7x7-add"][0]
    if "d8-f7x7-add" not in banks:
        return {}
    x, w = data
    x = x[-4:] / np.maximum(np.sqrt(np.mean(x[-4:]**2, axis=1, keepdims=True)), 1e-12)
    vectors, importance = [torch.as_tensor(a.reshape(-1, 8).copy(), device=args.device) for a in (x, w[-4:])]
    from src.formats.vector_scalar import book_bytes

    books = [torch.as_tensor(b, device=args.device) for b in
             read_books(layout, book_bytes(layout, banks["d8-f7x7-add"]))]
    result = {}
    for method in ("exact", "beam", "coordinate", "residual"):
        start = perf_counter()
        _, decoded = assign(vectors, importance, books, "additive", search=method)
        result[method] = {"weighted_sse": float(((vectors-decoded).square()*importance).sum().cpu()),
                          "seconds": perf_counter()-start}
    return result


def paired_screen(data, seed=1729, draws=2000):
    by_label = defaultdict(dict)
    for row in data["tensors"]:
        by_label[row["label"]][row["tensor"]] = row["weighted_error"]
    frequency = by_label["frequency"]
    chosen = np.random.default_rng(seed).integers(len(frequency), size=(draws, len(frequency)))
    reference = np.array(list(frequency.values()))
    result = {}
    for label, tensors in by_label.items():
        if tensors.keys() != frequency.keys():
            raise ValueError("paired vector screen requires common tensors")
        actual = np.array([tensors[name] for name in frequency])
        ratio = actual[chosen].sum(1)/reference[chosen].sum(1)
        result[label] = {"ratio": float(actual.sum()/reference.sum()), "ci95": np.quantile(ratio, [.025, .975]).tolist()}
    return {"ratio_to_frequency_weighted_nmse": result, "resampled_tensors": len(frequency), "draws": draws}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "pack"))
    parser.add_argument("--model", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--diagonal", type=Path, default=CALIBRATION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--objective", choices=("diagonal", "mse"), default="diagonal")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--training", type=int, default=28000)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--per-family", type=int, default=6)
    parser.add_argument("--labels", default=",".join(PRESETS))
    parser.add_argument("--books", type=Path, default=Path("results/v072/books.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    chosen = args.labels.split(",")
    diagonal = load_diagonal(args.diagonal)
    with np.load(args.diagonal, allow_pickle=False) as bank:
        calibration = json.loads(bank["__metadata__"].item())
    if calibration["revision"] != REVISION:
        parser.error("calibration revision differs from the pinned source")
    with Snapshot(args.model) as source:
        if args.stage == "pack":
            saved = json.loads(args.books.read_text(encoding="utf-8"))
            if saved["revision"] != REVISION:
                parser.error("book revision differs from the pinned source")
            result = {}
            for label in chosen:
                layout, _ = PRESETS[label]
                books = [np.asarray(b, dtype=np.float32) for b in saved["books"][label]]

                def settings(_name, tensor, importance):
                    x = sample(tensor, 6)
                    w = np.broadcast_to(1. if importance is None else importance, x.shape)
                    normal = np.sqrt(np.sum(x*x*w) / max(w.sum(), 1e-20)) if layout.scale_bits < 8 else 1.
                    return {"layout": layout, "books": books, "normalization": float(normal) or 1.}

                destination = Path("checkpoints") / f"v072-{label}"
                print(f"Packing {label}", flush=True)
                if not (destination / "manifest.json").exists():
                    pack(source, destination, codec=FORMAT, calibration=diagonal, calibration_metadata=calibration,
                         device=args.device, source_id=MODEL_ID, scalar_settings=settings)
                result[label] = storage_report(destination)
                write_json(args.output, result)
        else:
            rng = np.random.default_rng(args.seed)
            data = training_rows(source, diagonal, rng)
            banks = {}
            for label in chosen:
                print(f"Fitting {label}", flush=True)
                banks[label] = make_bank(*PRESETS[label], data, args)
            write_json(args.books, {"revision": REVISION, "books": {k: [b.tolist() for b in v] for k, v in banks.items()}})
            frequency = np.asarray(json.loads(Path("results/v06/book-frequency.json").read_text())
                                   ["books"]["default"]["values"], dtype=np.int8)
            result = bench(source, diagonal, banks, args, frequency)
            # Use genuinely disjoint rows for this search diagnostic, too.
            example = result["tensors"][0]
            tensor = source.tensors[example["tensor"]]
            col = example["first_column"]
            x = np.stack([tensor[i:i+1].float().numpy().ravel()[col:col+480] for i in example["rows"]])
            w = np.broadcast_to(diagonal.get(example["tensor"], np.ones(col+480))[col:col+480], x.shape).astype(np.float32)
            result["search_audit"] = search_audit((x, w), banks, args)
            result["paired_screen"] = paired_screen(result, args.seed)
    result.update({"revision": REVISION, "calibration": calibration, "seconds": perf_counter()-start,
                   "layouts": {k: asdict(PRESETS[k][0]) for k in chosen},
                   "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    if args.device.startswith("cuda"):
        import torch
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
