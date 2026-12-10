"""Run reproducible synthetic comparisons and scale/ratio sweeps."""

import argparse
import csv
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from benchmarks.metrics import Reconstruction, write_json
from src.formats.codec import V05_FORMATS, dequantize, quantize, statistics
from src.formats.scales import RATIOS, SCALE_NAMES, fit_codebook

NAMES = ("gaussian", "laplace", "uniform", "student-t", "heterogeneous", "outliers", "near-ternary")


def generate(name, count, rng):
    if name == "gaussian":
        values = rng.normal(size=count)
    elif name == "laplace":
        values = rng.laplace(scale=2**-.5, size=count)
    elif name == "uniform":
        values = rng.uniform(-3**.5, 3**.5, size=count)
    elif name == "student-t":
        values = rng.standard_t(3, size=count) / 3**.5
    elif name == "heterogeneous":
        factors = np.repeat(rng.choice([.25, .5, 1, 2, 4], (count + 4) // 5), 5)[:count]
        values = rng.normal(size=count) * factors
    elif name == "outliers":
        values = rng.normal(size=count) * np.where(rng.random(count) < .01, 16, 1)
    elif name == "near-ternary":
        factors = np.repeat(rng.choice([.75, 1., 1.5, 2.], (count + 4) // 5), 5)[:count]
        values = rng.choice([-1., 0., 1.], count, p=[.3, .4, .3]) * factors + rng.normal(0, .06, count)
    else:
        raise ValueError(name)
    return values.astype(np.float32)


def measure(x, name, *, device, ratio=2., scale="e4m4", method="fast", learned=None):
    start = perf_counter()
    encoded = quantize(x, name, scale=scale, ratio=ratio, device=device, method=method, learned=learned)
    elapsed = perf_counter() - start
    scores = Reconstruction()
    scores.update(x, dequantize(encoded))
    return {"format": name, "scale": scale, "ratio": ratio, "search": method,
            "seconds": elapsed, "payload_bpw": len(encoded.payload) * 8 / x.size,
            "serialized_bpw": len(encoded.to_bytes()) * 8 / x.size,
            **scores.summary(), **statistics(encoded)}


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(row["format"] for row in rows if row["phase"] == "comparison"))
    matrix = np.array([[next(row["nmse"] for row in rows if row["phase"] == "comparison"
                             and row["format"] == name and row["distribution"] == distribution)
                        for name in labels] for distribution in NAMES])
    fig, ax = plt.subplots(figsize=(13, 5))
    image = ax.imshow(np.log10(matrix), cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    fig.colorbar(image, ax=ax, label="log₁₀ NMSE")
    fig.tight_layout()
    fig.savefig(output / "nmse.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--sweep-count", type=int, default=40_000)
    parser.add_argument("--audit-count", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/synthetic"))
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if min(args.count, args.sweep_count, args.audit_count) < 80:
        parser.error("sample sizes must be at least 80")
    rng = np.random.SeedSequence(args.seed)
    rows = []
    settings = {**vars(args), "output": str(args.output), "python": platform.python_version(), "numpy": np.__version__}
    for distribution, seed in zip(NAMES, rng.spawn(len(NAMES))):
        train_seed, evaluation_seed = seed.spawn(2)
        data = generate(distribution, args.count, np.random.default_rng(evaluation_seed))
        training = generate(distribution, max(40_000, args.sweep_count), np.random.default_rng(train_seed))
        codebook = fit_codebook(training)
        config_search = [measure(training[:args.sweep_count], "mxt-h2", device=args.device,
                                 ratio=ratio, scale=scale, learned=codebook)
                         for scale in SCALE_NAMES for ratio in RATIOS]
        winner = min(config_search, key=lambda row: row["nmse"])
        comparison = [measure(data, name, device=args.device) for name in V05_FORMATS]
        tuned = measure(data, "mxt-h2", device=args.device, ratio=winner["ratio"],
                        scale=winner["scale"], learned=codebook)
        audit = [measure(data[:args.audit_count], "mxt-h2", device=args.device, method=method,
                         scale=winner["scale"], ratio=winner["ratio"], learned=codebook)
                 for method in ("fast", "exact")]
        for phase, records in (("tuning", config_search), ("comparison", comparison),
                               ("tuned-evaluation", [tuned]), ("exact-audit", audit)):
            rows.extend({"distribution": distribution, "phase": phase, **row} for row in records)
        print(f"{distribution}: {winner['scale']}, ratio {winner['ratio']:.4g}, NMSE {tuned['nmse']:.5g}", flush=True)
        write_json(args.output / "raw.json", {"settings": settings, "records": rows})
    extra = {"scale_codes", "modifier_ones", "modifier_count"}
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in rows[0] if key not in extra],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if args.plots:
        plot(rows, args.output)


if __name__ == "__main__":
    main()
