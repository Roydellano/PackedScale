"""Compare serialized V0.6 representations on held-out Qwen rows and synthetic weights."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import Reconstruction, write_json
from benchmarks.synthetic.run import NAMES, generate
from src.formats.codec import Encoded, dequantize, infer_global_scale, quantize, statistics
from src.formats.scales import RATIOS
from .analyze import select_ratio
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, locate, sample
from .vector_books import load_diagonal


def configurations(paths):
    variants = {name: (name, {}) for name in (
        "mxt-10", "mxfp4", "mxt-h2", "mxt-h2.3", "mxt-h2.8", "mxt2-h2",
        "mxt2-da2", "mxq-2.4", "mxq-2.5", "mxq-2.6", "mxq-2.7")}
    variants["da2-local"] = "mxt2-da2", {"profile": "local"}
    variants["da2-split"] = "mxt2-da2", {"profile": "split"}
    variants["da2-tile8"] = "mxt2-da2", {"mode_tile": 8}
    variants["da2-penalty"] = "mxt2-da2", {"complexity": .001}
    for ratio in RATIOS:
        if ratio != 2:
            variants[f"mxq-2.6-r{ratio:.8g}"] = "mxq-2.6", {"ratio": ratio}
    for path in paths:
        spec = json.loads(path.read_text(encoding="utf-8"))
        books = {key: np.asarray(book["values"], dtype=book["dtype"]) for key, book in spec["books"].items()}
        variants[path.stem] = "mxt2-h2-cb", {"books": books}
    return variants


def evaluate(matrix, diagonal, codec, kwargs, *, device, name, method="fast"):
    options = dict(kwargs)
    books = options.pop("books", {})
    if books:
        options["vector_book"] = books[name] if name in books else books.get(category(name), books["default"])
    start = perf_counter()
    encoded = quantize(matrix, codec, method=method, device=device, importance=diagonal,
                       global_scale=infer_global_scale(matrix, codec), **options)
    elapsed = perf_counter() - start
    packet = encoded.to_bytes()
    restored = Encoded.from_bytes(packet)
    decoded = dequantize(restored)
    residual = decoded - matrix
    weights = 1. if diagonal is None else diagonal
    metrics = Reconstruction()
    metrics.update(matrix, decoded)
    usage = statistics(restored) if codec in {"mxt2-da2", "mxt2-h2-cb"} else {}
    return metrics, {"weighted_error": float(np.sum(residual**2 * weights, dtype=np.float64)),
                     "weighted_energy": float(np.sum(matrix**2 * weights, dtype=np.float64)),
                     "quantization_seconds": elapsed, "serialized_bytes": len(packet),
                     "payload_bytes": len(encoded.payload), **usage}


def probe(source, diagonal, variants, args):
    rng = np.random.default_rng(args.seed)
    totals = defaultdict(Reconstruction)
    weighted = defaultdict(lambda: np.zeros(2))
    counts = {}
    records = []
    ratios = defaultdict(lambda: np.zeros(4))
    for name, tensor in source.tensors.items():
        if not is_weight(tensor):
            continue
        rows, *_ = tensor.get_shape()
        available = np.setdiff1d(np.arange(rows), np.linspace(0, rows - 1, min(rows, args.fit_rows), dtype=int))
        if not len(available):
            continue
        selected = np.sort(rng.choice(available, min(args.rows, len(available)), replace=False))
        matrix = np.stack([tensor[int(i):int(i)+1].float().numpy().reshape(-1) for i in selected])
        if args.ratio_study:
            study_ratios(tensor, matrix, diagonal.get(name), ratios, args)
        experiment = {}
        for label, (codec, kwargs) in variants.items():
            metric, record = evaluate(matrix, diagonal.get(name), codec, kwargs, device=args.device, name=name)
            totals[label].merge(metric)
            weighted[label] += [record["weighted_error"], record["weighted_energy"]]
            for field in ("mode_counts", "vector_counts"):
                if field in record:
                    samples = np.asarray(record.pop(field), dtype=np.int64)
                    counts.setdefault(label, np.zeros_like(samples))[:] += samples
            experiment[label] = {**metric.summary(), **record}
        records.append({"tensor": name, "rows": selected.tolist(), "calibrated": name in diagonal, "formats": experiment})
        if len(records) % 50 == 0:
            print(f"Compared {len(records)} held-out matrices", flush=True)
    summary = {}
    for label, metric in totals.items():
        total = [record["formats"][label] for record in records]
        sse, signal = weighted[label]
        entry = {**metric.summary(), "weighted_nmse": float(sse / signal),
                 "quantization_seconds": sum(row["quantization_seconds"] for row in total),
                 "payload_bpw": 8 * sum(row["payload_bytes"] for row in total) / metric.count}
        if label in counts:
            frequency = counts[label]
            p = frequency[frequency > 0] / frequency.sum()
            entry.update({"counts": frequency.tolist(), "used_entries": len(p), "unused_entries": len(frequency) - len(p),
                          "assignment_entropy_bits": float(-np.sum(p * np.log2(p)))})
        summary[label] = entry
    synthetic = {}
    for name in NAMES:
        matrix = generate(name, args.synthetic_count, rng)[None, :] * .025
        synthetic[name] = {}
        for label, (codec, kwargs) in variants.items():
            metric, result = evaluate(matrix, None, codec, kwargs, device=args.device, name=name)
            synthetic[name][label] = {**metric.summary(), **result}
    ratio_study = {name: {"weighted_nmse": float(sse/energy), "ratio_metadata_bytes": int(prefix),
                          "seconds": elapsed}
                   for name, (sse, energy, prefix, elapsed) in ratios.items()}
    return {"settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                         if key != "book"},
            "books": [str(path) for path in args.book], "aggregate": summary, "tensors": records,
            "synthetic": synthetic, "h2_ratio_study": ratio_study}


def study_ratios(tensor, matrix, diagonal, totals, args):
    training = sample(tensor, args.fit_rows)
    for name, group in (("fixed-2", None), ("tensor", None), ("sampled-group-2", 2), ("channel", 1)):
        started = perf_counter()
        if group is not None:
            chosen = select_ratio(matrix, "mxt2-h2", device=args.device, importance=diagonal, scope="channel", group=group)
        elif name == "tensor":
            chosen = select_ratio(training, "mxt2-h2", device=args.device, importance=diagonal)
        else:
            chosen = 2.
        packet = quantize(matrix, "mxt2-h2", ratio=chosen, importance=diagonal, method="fast",
                          device=args.device, ratio_group=group or 1)
        error = dequantize(Encoded.from_bytes(packet.to_bytes())) - matrix
        weights = 1. if diagonal is None else diagonal
        bytes_used = (len(matrix)+group-1)//group if group else 0
        totals[name] += [np.sum(error**2 * weights), np.sum(matrix**2 * weights), bytes_used, perf_counter()-started]


def vector_audit(source, diagonal, variants, args):
    candidates = {label: codec for label, codec in variants.items()
                  if label in {"mxt-h2", "book-legacy", "book-frequency", "book-structured", "book-float"}}
    if "book-legacy" not in candidates:
        raise ValueError("the exact audit requires the trained legacy-compatible book")
    rng = np.random.default_rng(args.seed)
    tensors = defaultdict(list)
    for name, tensor in source.tensors.items():
        if is_weight(tensor) and np.prod(tensor.get_shape()[1:]) >= 80 and tensor.get_shape()[0] > args.fit_rows:
            tensors[category(name)].append((name, tensor))
    records = []
    summary = {}
    for family, options in sorted(tensors.items()):
        for i in rng.choice(len(options), min(2, len(options)), replace=False):
            name, tensor = options[i]
            rows = tensor.get_shape()[0]
            available = np.setdiff1d(np.arange(rows), np.linspace(0, rows-1, args.fit_rows, dtype=int))
            row = int(rng.choice(available))
            values = tensor[row:row+1].float().numpy().reshape(1, -1)
            blocks = int(rng.integers(values.shape[1]//40-1))
            region = slice(40*blocks, 40*(blocks+2))
            values = values[:, region]
            weights = diagonal[name][region] if name in diagonal else None
            entries = {}
            for label, (codec, kwargs) in candidates.items():
                for method in ("fast", "exact"):
                    _, score = evaluate(values, weights, codec, kwargs, device=args.device, name=name, method=method)
                    key = f"{label}-{method}"
                    entries[key] = {k: v for k, v in score.items()
                                    if k in {"weighted_error", "weighted_energy", "quantization_seconds"}}
                    total = summary.setdefault(key, dict.fromkeys(entries[key], 0.))
                    for k, v in entries[key].items():
                        total[k] += v
            h2_error = entries["mxt-h2-exact"]["weighted_error"]
            cb_error = entries["book-legacy-exact"]["weighted_error"]
            if cb_error > h2_error + 1e-10 * max(1., entries["mxt-h2-exact"]["weighted_energy"]):
                raise ValueError(f"legacy vector superset failed on {name}")
            records.append({"family": family, "tensor": name, "row": row, "first_column": region.start,
                            "weight_count": 80, "results": entries})
    for value in summary.values():
        value["weighted_nmse"] = value["weighted_error"] / value["weighted_energy"]
    return {"revision": args.revision, "seed": args.seed, "device": args.device, "records": records,
            "aggregate": summary, "scale": "e4m4", "ratio": 2.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--diagonal", type=Path)
    parser.add_argument("--book", type=Path, action="append", default=[])
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--fit-rows", type=int, default=8)
    parser.add_argument("--synthetic-count", type=int, default=4000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ratio-study", action="store_true", help="compare tensor, sampled grouped and per-row H2 ratios")
    parser.add_argument("--vector-audit-only", action="store_true", help="compare exhaustive and shortlist search on Qwen blocks")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.fit_rows, args.synthetic_count) < 1:
        parser.error("sample sizes must be positive")
    with Snapshot(locate(args.model, args.revision)) as source:
        experiment = vector_audit if args.vector_audit_only else probe
        results = experiment(source, load_diagonal(args.diagonal), configurations(args.book), args)
    write_json(args.output, results)


if __name__ == "__main__":
    main()
