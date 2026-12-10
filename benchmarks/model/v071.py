"""Screen, audit and export the independently coded scalar formats."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import Reconstruction, write_json
from benchmarks.synthetic.run import NAMES, generate
from src.formats.codec import Encoded, dequantize
from src.formats.scalar import Layout, alphabet_bytes, encode, fields, scale_grid
from src.formats.scales import fit_codebook, scale_table
from src.quantization.scalar import exact_float, fit_levels, lloyd_max, solve
from .checkpoint import pack, storage_report
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, locate, sample
from .vector_books import load_diagonal

RATIOS = (1.25, math.sqrt(2), 1.5, 2, 2.5, math.sqrt(8), 3, 3.25, 3.5, 4, 5, 6, 8)
ASYMMETRIC = ((-2, -1, 0, 1), (-1, 0, 1, 2), (-3, -1, 0, 2), (-2, 0, 1, 3))
CALIBRATION = Path("results/model/diagonal.npz")


def symmetric(ratio, zero=False):
    return (-ratio, -1, 0, 1, ratio) if zero else (-ratio, -1, 1, ratio)


@dataclass(frozen=True)
class Variant:
    layout: Layout
    levels: tuple
    scope: str = "fixed"
    learning: str = ""
    weighted: bool = True
    ratio_search: tuple = ()


def variants():
    trials = {}

    def add(label, family, group, levels, bits=8, packing="direct", scale="e4m4", external="tensor", **kwargs):
        if bits in (4, 6):
            scale = "log-relative"
        trials[label] = Variant(Layout(family, group, bits, packing, scale, external), levels, **kwargs)

    for width in (8, 10, 16, 20, 32, 40, 64, 128):
        add(f"i2-g{width}", "mxi2", width, symmetric(3))
    for width, bits in ((16, 4), (20, 4), (32, 4), (40, 4), (64, 4), (16, 6), (32, 6), (40, 6)):
        add(f"i2-g{width}-s{bits}", "mxi2", width, symmetric(3), bits)
    for width, bits in ((16, 8), (20, 4), (32, 8), (40, 8), (64, 8)):
        for ratio in (2, math.sqrt(8), 4):
            add(f"i2-g{width}-s{bits}-r{ratio:.6g}", "mxi2", width, symmetric(ratio), bits)
    for ratio in RATIOS:
        add(f"i2-r{ratio:.6g}", "mxi2", 40, symmetric(ratio))
    for scope in ("tensor", "group"):
        add(f"i2-ratio-{scope}", "mxi2", 40, symmetric(3), scope=scope, ratio_search=RATIOS)
    for i, levels in enumerate(ASYMMETRIC + ((-2, -1, 0, 1),)):
        for mirror in (False, True):
            book = tuple(-value for value in reversed(levels)) if mirror else levels
            add(f"i2-zero-{i}{'m' if mirror else ''}", "mxi2", 20, book)
    for scope in ("tensor", "group"):
        add(f"i2-zero-{scope}", "mxi2", 20, ASYMMETRIC[0], scope=scope)
    for scope in ("model", "family", "tensor", "group"):
        for learning in ("symmetric", "asymmetric", "zero"):
            initial = ASYMMETRIC[0] if learning == "zero" else symmetric(3)
            add(f"i2-learned-{scope}-{learning}", "mxi2", 20, initial, scope=scope, learning=learning)
    add("i2-learned-model-unweighted", "mxi2", 20, symmetric(3), scope="model", learning="asymmetric", weighted=False)
    for scope in ("family", "tensor"):
        add(f"i2-lloyd-{scope}", "mxi2", 20, symmetric(3), scope=scope, learning="lloyd")
        add(f"i2-serialized-{scope}", "mxi2", 20, symmetric(3), scope=scope, learning="serialized")
    for scale in ("e8m0", "e5m3", "log8", "learned"):
        add(f"i2-{scale}", "mxi2", 40, symmetric(3), scale=scale)
        add(f"q5-{scale}", "mxq-scalar", 40, symmetric(3, True), packing="5x12", scale=scale)
    for external in ("tensor", "channel"):
        add(f"i2-external-{external}", "mxi2", 0, symmetric(3), 0, external=external)
    for width in (10, 20, 40, 80, 160):
        add(f"q5-g{width}", "mxq-scalar", width, symmetric(math.sqrt(8), True), packing="5x12")
    for width, bits, packing in ((36, 8, "6x14"), (39, 8, "3x7"), (45, 8, "3x7"),
                                 (60, 8, "3x7"), (60, 8, "6x14"), (24, 6, "6x14"), (20, 4, "5x12")):
        add(f"q5-{packing}-g{width}-s{bits}", "mxq-scalar", width, symmetric(math.sqrt(8), True), bits, packing)
    for width in (40, 80):
        for ratio in RATIOS:
            add(f"q5-g{width}-r{ratio:.6g}", "mxq-scalar", width, symmetric(ratio, True), packing="5x12")
        for scope in ("tensor", "group"):
            add(f"q5-g{width}-ratio-{scope}", "mxq-scalar", width, symmetric(3, True), packing="5x12",
                scope=scope, ratio_search=RATIOS)
        for style, level in (("symmetric", symmetric(3, True)), ("zero", (-4, -1, 0, 1.5, 3))):
            add(f"q5-g{width}-learned-{style}", "mxq-scalar", width, level, packing="5x12",
                scope="family", learning=style)
            add(f"q5-g{width}-learned-tensor-{style}", "mxq-scalar", width, level, packing="5x12",
                scope="tensor", learning=style)
        add(f"q5-g{width}-asym", "mxq-scalar", width, (-4, -1, 0, 1.5, 3), packing="5x12")
    for family in ("mx6", "mx7"):
        widths = (15, 30, 60, 120) if family == "mx6" else (20, 40, 80)
        for width in widths:
            packing = "3x8" if family == "mx6" else "10x29"
            for a, b in ((2, 3), (2, 4), (3, 6)):
                book = (-b, -a, -1, 1, a, b) if family == "mx6" else (-b, -a, -1, 0, 1, a, b)
                add(f"{family}-g{width}-a{a}b{b}", family, width, book, packing=packing)
            add(f"{family}-g{width}-learned", family, width, book, packing=packing, scope="family", learning="symmetric")
        if family == "mx6":
            for width in (30, 40, 60, 120):
                add(f"mx6-dense-g{width}", family, width, (-6, -3, -1, 1, 3, 6), packing="5x13")
                add(f"mx6-dense-g{width}-learned", family, width, (-6, -3, -1, 1, 3, 6),
                    packing="5x13", scope="family", learning="symmetric")
            add("mx6-zero", family, 30, (-4, -2, -1, 0, 1, 3), packing="3x8")
        else:
            for width in (16, 32, 40):
                add(f"mx7-direct-g{width}", family, width, (-4, -2, -1, 0, 1, 2, 4))
    for width in (16, 32, 40, 64, 80, 128):
        add(f"int3-g{width}", "int3", width, (-4, -3, -2, -1, 0, 1, 2, 3))
    add("int3-symmetric", "int3", 40, (-7, -5, -3, -1, 1, 3, 5, 7))
    add("int3-learned", "int3", 40, (-7, -5, -3, -1, 1, 3, 5, 7), scope="family", learning="symmetric")
    return trials


def family(name):
    if ".mlp." in name:
        return name.rsplit(".", 2)[1]
    return category(name)


def weights_for(matrix, diagonal, enabled=True):
    return np.broadcast_to(diagonal if diagonal is not None and enabled else 1., matrix.shape)


def blocks(matrix, weights, width):
    padding = -matrix.shape[-1] % width
    return tuple(np.pad(a, ((0, 0), (0, padding))).reshape(-1, width) for a in (matrix, weights))


def normalization_for(matrix, diagonal, variant, levels):
    layout = variant.layout
    if layout.scale_bits in (4, 6):
        w = weights_for(matrix, diagonal)
        return float(np.sqrt(np.sum(w * matrix ** 2) / max(w.sum(), 1e-30)) / np.sqrt(np.mean(np.asarray(levels) ** 2))) or 1.
    if layout.scale_bits or layout.external == "channel":
        return 1.
    values = matrix.reshape(1, -1)
    importance = weights_for(matrix, diagonal).reshape(1, -1)
    return float(solve(values, importance, np.asarray(levels, dtype=float), None)[0][0]) or 1.


def fit_book(variant, matrix, diagonal, device):
    width = variant.layout.group
    weights = weights_for(matrix, diagonal, variant.weighted)
    if variant.ratio_search or (variant.scope in {"tensor", "group"} and not variant.learning):
        if variant.ratio_search:
            options = [symmetric(ratio, variant.layout.family == "mxq-scalar") for ratio in variant.ratio_search]
        else:
            options = list(dict.fromkeys(ASYMMETRIC + tuple(tuple(-q for q in reversed(v)) for v in ASYMMETRIC)))
        x, w = blocks(matrix, weights, width)
        table = scale_grid(variant.layout)
        best = (float("inf"), options[0])
        for book in options:
            code, digits = solve(x, w, np.asarray(book, dtype=float), table, device=device)
            error = float(np.sum(w * (x - table[code, None] * np.asarray(book)[digits]) ** 2))
            best = min(best, (error, book))
        return best[1]
    if variant.learning:
        if variant.learning == "lloyd":
            return lloyd_max(matrix, weights, variant.levels, width=width).tolist()
        if variant.learning == "serialized":
            return fit_levels(matrix, weights, variant.levels, style="asymmetric", width=width,
                              grid=scale_grid(variant.layout)).tolist()
        return fit_levels(matrix, weights, variant.levels, style=variant.learning, width=width).tolist()
    return variant.levels


def tune(variant, matrix, diagonal, levels):
    normal = normalization_for(matrix, diagonal, variant, levels)
    learned = None
    if variant.layout.scale == "learned":
        # Fit scales directly in coefficient units using distinct fitting rows.
        width = variant.layout.group
        complete = matrix.ravel()[:matrix.size // width * width]
        sample_scale = fit_codebook(complete, width) if np.any(complete) else scale_table("log8")
        learned = sample_scale / np.sqrt(np.mean(np.asarray(levels) ** 2))
    return dict(layout=variant.layout, levels=levels, normalization=normal, learned=learned,
                kind="f2" if variant.learning else None)


def measure(x, diagonal, settings, device, *, objective=True):
    start = perf_counter()
    packet = encode(x, **settings, importance=diagonal if objective else None, device=device)
    data = packet.to_bytes()
    restored = Encoded.from_bytes(data)
    decoded = dequantize(restored)
    seconds = perf_counter() - start
    metric = Reconstruction()
    metric.update(x, decoded)
    w = weights_for(x, diagonal)
    error = np.square(x - decoded)
    _, books, _, _, digits, codes = fields(restored)
    width = settings["layout"].group or x.shape[-1]
    sizes = digits.reshape(len(x), -1)[:, :x.shape[-1]]
    counts = np.bincount(sizes.ravel(), minlength=books.shape[-1])
    p = counts[counts != 0] / counts.sum()
    saturation = None
    if codes is not None:
        table_size = len(scale_grid(settings["layout"], settings.get("learned")))
        saturation = [float(np.mean(codes == 0)), float(np.mean(codes == table_size - 1))]
    sse = float(np.sum(error * w))
    energy = float(np.sum(x.astype(np.float64) ** 2 * w))
    return {"weighted_nmse": sse / energy if energy else None, "weighted_sse": sse, "weighted_energy": energy,
            "max_error": float(np.sqrt(error.max())), "counts": counts.tolist(),
            "entropy": float(-np.dot(p, np.log2(p))), "scale_saturation_min_max": saturation,
            "seconds": seconds, "layout": asdict(settings["layout"]), "serialized_bytes": len(data),
            "payload_bytes": len(packet.payload), "codebook_bytes": len(packet.alphabet),
            "actual_bpw": len(data) * 8 / x.size, "padding_weights": x.shape[0] * (math.ceil(x.shape[1] / width) * width - x.shape[1]),
            **metric.summary()}


def pooled(source, diagonal, rng, fit_rows):
    pool = defaultdict(list)
    for name, tensor in source.tensors.items():
        if not is_weight(tensor):
            continue
        x = sample(tensor, fit_rows)
        if x.shape[1] < 120:
            continue
        start = int(rng.integers(0, x.shape[1] - 120 + 1))
        x = x[:3, start:start+120]
        w = weights_for(x, None if name not in diagonal else diagonal[name][start:start+120])
        pool[family(name)].append((x.copy(), w.copy()))
        pool["model"].append((x.copy(), w.copy()))
    return {key: tuple(np.concatenate([row[i] for row in value]) for i in (0, 1)) for key, value in pool.items()}


def make_books(source, diagonal, configurations, fit_rows, seed, device):
    pool = pooled(source, diagonal, np.random.default_rng(seed), fit_rows)
    books = {}
    for label, variant in configurations.items():
        if variant.scope in ("model", "family"):
            keys = ("model",) if variant.scope == "model" else sorted(set(pool) - {"model"})
            books[label] = {key: fit_book(variant, *pool[key], device) for key in keys}
            books[label].setdefault("model", fit_book(variant, *pool["model"], device))
    return books


def supported_weight_sample(tensor, fit_rows, rows, rng):
    n = tensor.get_shape()[0]
    ids = np.setdiff1d(np.arange(n), np.linspace(0, n-1, min(fit_rows, n), dtype=int))
    if not len(ids):
        return None, None
    choice = np.sort(rng.choice(ids, min(rows, len(ids)), replace=False))
    x = np.stack([tensor[int(i):int(i+1)].float().numpy().reshape(-1) for i in choice])
    return choice, x


def for_tensor(variant, label, name, fitting, diagonal, banks, device):
    if variant.scope == "tensor":
        levels = fit_book(variant, fitting, diagonal, device)
    elif variant.scope in ("model", "family"):
        bank = banks[label]
        levels = bank.get(family(name), bank["model"])
    else:
        levels = variant.levels
    return tune(variant, fitting, diagonal, levels)


def for_archive(variant, label, name, tensor, diagonal, banks, args):
    fitting = sample(tensor, args.fit_rows)
    settings = for_tensor(variant, label, name, fitting, diagonal, banks, args.device)
    if variant.scope == "group":
        # Packing can use the deployment rows, including the rows used to fit coefficients.
        rows = tensor.get_shape()[0]
        books = []
        for start in range(0, rows, 64):
            stop = min(start + 64, rows)
            local = tensor[start:min(start + 4, stop)].float().numpy().reshape(-1, fitting.shape[1])
            books.append(fit_book(variant, local, diagonal, args.device))
        settings.update(levels=books, book_group=64)
    return settings


def screen(source, args, diagonal, configurations, banks):
    rng = np.random.default_rng(args.seed + 1)
    eligible = defaultdict(list)
    for name, tensor in source.tensors.items():
        if is_weight(tensor):
            eligible[family(name)].append(name)
    permits = {name for names in eligible.values()
               for name in (rng.choice(names, min(args.tensors_per_family, len(names)), replace=False)
                            if args.tensors_per_family else names)}
    records = []
    aggregated = defaultdict(lambda: defaultdict(lambda: [0., 0., 0., 0., 0, 0]))
    for name, tensor in source.tensors.items():
        if name not in permits:
            continue
        choice, x = supported_weight_sample(tensor, args.fit_rows, args.rows, rng)
        if x is None:
            continue
        fitting = sample(tensor, args.fit_rows)
        diag = diagonal.get(name)
        record = {}
        for label, variant in configurations.items():
            settings = for_tensor(variant, label, name, fitting, diag, banks, args.device)
            if variant.scope == "group":
                # Model channel grouping uses contiguous groups of 64. Avoid all probe rows when fitting.
                books = []
                for channel in choice:
                    lo = int(channel) // 64 * 64
                    available = np.setdiff1d(np.arange(lo, min(lo+64, tensor.get_shape()[0])), choice)[:4]
                    local = np.stack([tensor[int(i):int(i)+1].float().numpy().reshape(-1) for i in available]) if len(available) else fitting
                    books.append(fit_book(variant, local, diag, args.device))
                settings.update(levels=books, book_group=1)
            result = measure(x, diag, settings, args.device)
            record[label] = {k: result[k] for k in ("nmse", "mse", "weighted_nmse", "weighted_sse", "weighted_energy",
                                                     "serialized_bytes", "payload_bytes", "codebook_bytes", "seconds")}
            for bucket in ("all", family(name)):
                a = aggregated[bucket][label]
                additions = [result["weighted_sse"], result["weighted_energy"], result["mse"] * x.size,
                             float(np.sum(x.astype(np.float64)**2)), result["serialized_bytes"], x.size]
                for i, value in enumerate(additions):
                    a[i] += value
        records.append({"name": name, "family": family(name), "rows": choice.tolist(), "has_diagonal": diag is not None,
                        "variants": record})
        if len(records) % 25 == 0:
            print(f"Screened {len(records)} matrices", flush=True)
    summary = {bucket: {label: {"weighted_nmse": a[0]/a[1], "nmse": a[2]/a[3], "sample_serialized_bpw": a[4]*8/a[5],
                                "weights": a[5], "seconds": sum(r["variants"][label]["seconds"] for r in records
                                if bucket in ("all", r["family"]))}
                        for label, a in values.items()} for bucket, values in aggregated.items()}
    return {"summary": summary, "matrices": records, "books": banks}


def synthetic(args, configurations):
    rng = np.random.default_rng(args.seed)
    out = {}
    for name in NAMES:
        # The importance profile is synthetic, with position dependence shared by all variants.
        w = np.exp(rng.normal(0, .6, 4096))
        x = generate(name, math.ceil(args.count / len(w)) * len(w), rng).reshape(-1, len(w)) * .025
        training = generate(name, 8 * len(w), rng).reshape(-1, len(w)) * .025
        out[name] = {}
        for label, variant in configurations.items():
            levels = fit_book(variant, training, w, args.device)
            settings = tune(variant, training, w, levels)
            out[name][label] = measure(x, w, settings, args.device)
        print(f"Measured {x.size:,} weights per variant on {name}", flush=True)
    return {"synthetic": out}


def audit(source, args, diagonal, configurations, banks):
    rng = np.random.default_rng(args.seed)
    selected = defaultdict(list)
    for name, tensor in source.tensors.items():
        if is_weight(tensor) and tensor.get_shape()[0] > args.fit_rows and np.prod(tensor.get_shape()[1:]) >= 320:
            selected[family(name)].append((name, tensor))
    metrics = defaultdict(lambda: defaultdict(float))
    records = []
    for key, tensors in sorted(selected.items()):
        for index in rng.choice(len(tensors), min(3, len(tensors)), replace=False):
            name, tensor = tensors[index]
            choice, x = supported_weight_sample(tensor, args.fit_rows, 3, rng)
            training = sample(tensor, args.fit_rows)
            diagonal_full = diagonal.get(name)
            for label, variant in configurations.items():
                width = variant.layout.group
                if not width:
                    continue
                settings = for_tensor(variant, label, name, training, diagonal_full, banks, args.device)
                band = int(rng.integers(x.shape[1]//width-1)) * width
                region = slice(band, band+2*width)
                weight = weights_for(x[:, region], None if diagonal_full is None else diagonal_full[region])
                original, w = blocks(x[:, region], weight, width)
                data, kind = alphabet_bytes(settings["levels"], settings["kind"])
                q = np.frombuffer(data, dtype="<" + kind).astype(float)
                table = scale_grid(variant.layout, settings["learned"]) * settings["normalization"]
                row = {"tensor": name, "variant": label, "rows": choice.tolist(), "first_column": band,
                       "energy": float(np.sum(w * original ** 2))}
                for method in ("fast", "exact", "float32-oracle", "weight-only"):
                    start = perf_counter()
                    if method == "float32-oracle":
                        solved = [exact_float(v, weight, q) for v, weight in zip(original, w)]
                        scale, digits = np.array([v[0] for v in solved]), np.stack([v[1] for v in solved])
                    else:
                        mode = "fast" if method == "weight-only" else method
                        code, digits = solve(original, np.ones_like(w) if method == "weight-only" else w,
                                             q, table, method=mode)
                        scale = table[code]
                    row[method] = {"sse": float(np.sum(w * (original - scale[:, None]*q[digits])**2)),
                                   "seconds": perf_counter() - start}
                    metrics[label][method] += row[method]["sse"]
                    metrics[label][method + "_seconds"] += row[method]["seconds"]
                metrics[label]["energy"] += row["energy"]
                records.append(row)
    return {"totals": metrics, "records": records}


def main(configurations=None, *, prefix="v071"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "synthetic", "audit", "pack"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=".cache/qwen35-4b-base")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--diagonal", type=Path, default=CALIBRATION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--fit-rows", type=int, default=8)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--tensors-per-family", type=int, default=0)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--variants", help="comma-separated preset names")
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    configurations = variants() if configurations is None else configurations
    if args.variants:
        configurations = {label: configurations[label] for label in args.variants.split(",")}
    else:
        configurations = {label: value for label, value in configurations.items()
                          if not label.startswith(("i2-lloyd-", "i2-serialized-"))}
    if args.stage == "pack" and not args.variants:
        parser.error("pack requires selected variants")
    started = perf_counter()
    bank = load_diagonal(args.diagonal)
    with np.load(args.diagonal, allow_pickle=False) as file:
        calibration = json.loads(file["__metadata__"].item())
    if calibration["revision"] != args.revision:
        parser.error("calibration revision differs from the checkpoint")
    if args.stage == "synthetic":
        result = synthetic(args, configurations)
    else:
        with Snapshot(locate(args.model, args.revision)) as source:
            if args.stage == "screen":
                banks = make_books(source, bank, configurations, args.fit_rows, args.seed, args.device)
                result = screen(source, args, bank, configurations, banks)
            elif args.stage == "audit":
                banks = make_books(source, bank, configurations, args.fit_rows, args.seed, args.device)
                result = audit(source, args, bank, configurations, banks)
            else:
                banks = make_books(source, bank, configurations, args.fit_rows, args.seed, args.device)
                entries = {}
                for label, variant in configurations.items():
                    destination = args.root / (prefix + "-" + label)
                    print(f"Packing {label}", flush=True)
                    if not (destination / "manifest.json").is_file():
                        pack(source, destination, codec=variant.layout.family, device=args.device, method="fast",
                             calibration=bank, calibration_metadata=calibration, scale=variant.layout.scale,
                             source_id=MODEL_ID, revision=args.revision,
                             scalar_settings=lambda name, tensor, diag: for_archive(
                                 variant, label, name, tensor, diag, banks, args))
                    entries[label] = storage_report(destination)
                    write_json(args.output, {"results": entries})
                result = {"results": entries, "books": banks}
    result.update({"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   "variants": {key: asdict(value) for key, value in configurations.items()},
                   "wall_seconds": perf_counter() - started, "calibration": calibration})
    if args.device.startswith("cuda"):
        import torch

        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
