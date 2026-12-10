"""Plot measured quality and archive storage for one matched evaluation run."""

import argparse
import json
from pathlib import Path

from benchmarks.metrics import write_json

NOMINAL = {"bf16": 16., "mxfp8": 8.25, "mxfp4": 4.25, "nvfp4": 4.5, "t158": 1.60,
           "mxt-10": 2., "mxt-h1.8": 1.8, "mxt-h1.9": 1.9, "mxt-h2": 2.,
           "mxt-h2.05": 2.05, "mxt-h2.3": 2.3, "mxt-h2.8": 2.8,
           "mxt2-h2": 2., "mxt2-da2": 2., "mxt2-h2-cb": 2.,
           "mxq-2.4": 2.4, "mxq-2.5": 2.5, "mxq-2.6": 2.6, "mxq-2.7": 2.7}

LABELED = {"bf16": "BF16", "mxfp4": "MXFP4", "nvfp4": "NVFP4",
           "mxt-h2-diagonal": "Original H2", "mxt2-da2": "DA2",
           "mxt2-h2-cb-frequency": "CB frequency", "mxt-h2.3": "H2.3",
           "mxq-2.5": "MXQ-2.5", "mxq-2.6": "MXQ-2.6 repack", "mxq-2.6-rsqrt8": "MXQ-2.6 direct"}


def tradeoff(points, x, y, *, higher=False):
    values = [(point["name"], x(point), y(point)) for point in points]
    rows = sorted((name, a, -b if higher else b) for name, a, b in values if a is not None and b is not None)
    result = []
    best = float("inf")
    last = None
    for name, a, b in sorted(rows, key=lambda row: (row[1], row[2], row[0])):
        if b < best or (a, b) == last:
            result.append(name)
            best, last = b, (a, b)
    return {"frontier": result, "dominated": [name for name, _, _ in rows if name not in result]}


def frontier(points, metric):
    return tradeoff(points, lambda row: row["archive_bpw"], lambda row: row["perplexity"].get(metric))["frontier"]


def paired_ppl(reference, candidate, draws, seed):
    import numpy as np

    a = np.asarray(reference.get("window_losses", []))
    b = np.asarray(candidate.get("window_losses", []))
    if not draws or len(a) < 2 or a.shape != b.shape or (a[:, 1] != b[:, 1]).any():
        return None
    indices = np.random.default_rng(seed).integers(len(a), size=(draws, len(a)))
    delta = np.exp((b[indices, 0] - a[indices, 0]).sum(1) / a[indices, 1].sum(1))
    return {"ppl_ratio": candidate["perplexity"] / reference["perplexity"],
            "paired_window_bootstrap_ci95": np.quantile(delta, [.025, .975]).tolist()}


def scale_groups(codec, counts, profile=None):
    if codec == "mxt2-da2" and counts and sum(counts):
        return sum(n * k for n, k in zip(counts, (1, 4 if profile == "split" else 2, 4, 8))) / sum(counts)
    return {"mxt-h1.8": 4, "mxt-h1.9": 4, "mxt-h2": 8, "mxt2-h2": 8, "mxt-h2.05": 10,
            "mxt-h2.3": 20, "mxt-h2.8": 40, "mxt2-h2-cb": 1, "mxq-2.6": 1,
            "mxq-2.7": 1, "mxq-2.5": .5, "mxq-2.4": 0, "mxfp4": 1.25, "nvfp4": 2.5,
            "mxfp8": 1.25, "mxt-10": 4}.get(codec)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--tasks", type=Path, help="matched downstream cohort")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.evaluation.read_text())
    if not data["results"]:
        raise ValueError("no measured model records")
    tasks = json.loads(args.tasks.read_text()) if args.tasks else {}
    if tasks and tasks["protocol"]["revision"] != data["protocol"]["revision"]:
        raise ValueError("task and perplexity evaluations use different checkpoint revisions")
    points = []
    reference = data["results"].get("mxt-h2-diagonal", data["results"].get("bf16", {})).get("perplexity", {})
    paired = {}
    successor_reference = data["results"].get("mxt2-h2", {}).get("perplexity", {})
    relative = {}
    adaptation = {}
    for name, record in data["results"].items():
        label = name.removeprefix("recovery-")
        codec = next((key for key in sorted(NOMINAL, key=len, reverse=True) if label == key or label.startswith(key + "-")), None)
        task = tasks.get("results", {}).get(name, {}).get("tasks", {}).get("results", {}).get("mmlu", {})
        storage = record["storage"]
        pack_seconds = storage.get("seconds") if "qat" not in name and name != "mxq-2.6" else None
        paired[name] = {corpus: paired_ppl(reference[corpus], value, data["protocol"].get("bootstrap", 0),
                                           data["protocol"]["seed"])
                        for corpus, value in record["perplexity"].items() if corpus in reference}
        if name.startswith("mxt2-"):
            relative[name] = {corpus: paired_ppl(successor_reference[corpus], value, data["protocol"].get("bootstrap", 0),
                                                data["protocol"]["seed"])
                              for corpus, value in record["perplexity"].items() if corpus in successor_reference}
        if name.endswith("-qat"):
            parent = "mxt-h2-diagonal" if name == "mxt-h2-qat" else name.removesuffix("-qat")
            baseline = data["results"].get(parent, {}).get("perplexity", {})
            adaptation[name] = {corpus: paired_ppl(baseline[corpus], value, data["protocol"].get("bootstrap", 0),
                                                  data["protocol"]["seed"])
                                for corpus, value in record["perplexity"].items() if corpus in baseline}
        points.append({"name": name, "nominal_bpw": NOMINAL.get(codec), "archive_bpw": record["storage"]["bpw"],
                       "coverage": record["storage"]["coverage"], "archive_bytes": record["storage"]["bytes"],
                       "perplexity": {key: entry["perplexity"] for key, entry in record["perplexity"].items()},
                       "wikitext2_ppl_reduction": 1 - record["perplexity"]["wikitext2"]["perplexity"] /
                       reference["wikitext2"]["perplexity"] if "wikitext2" in reference
                       and "wikitext2" in record["perplexity"] else None,
                       "kl": record.get("diagnostics", {}).get("kl_bf16_to_candidate"),
                       "mmlu_accuracy": task.get("acc,none"), "mmlu_stderr": task.get("acc_stderr,none"),
                       "quantization_seconds": pack_seconds,
                       "conversion_seconds": storage.get("conversion_seconds"), "inference_seconds": record.get("wall_seconds"),
                       "peak_inference_allocated_bytes": record.get("peak_inference_allocated_bytes"),
                       "scale_groups_per_40": scale_groups(codec, storage.get("mode_counts"),
                                                          storage.get("adaptive", {}).get("profile")),
                       "vector_lookups_per_40": 8 if codec == "mxt2-h2-cb" else 0,
                       "treatment": "qat" if "qat" in name else "reference" if name == "bf16" else "ptq"})
    metrics = sorted(set.intersection(*(set(p["perplexity"]) for p in points)))
    if not metrics:
        raise ValueError("no common perplexity evaluations")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fronts = {key: frontier(points, key) for key in metrics}
    archive = lambda row: row["archive_bpw"]
    comparisons = {key: tradeoff(points, archive, lambda row: row["perplexity"].get(key)) for key in metrics}
    comparisons["kl"] = tradeoff(points, archive, lambda row: row["kl"])
    comparisons["mmlu"] = tradeoff(points, archive, lambda row: row["mmlu_accuracy"], higher=True)
    comparisons["packing_vs_wikitext2"] = tradeoff(points, lambda row: row["quantization_seconds"],
                                                  lambda row: row["wikitext2_ppl_reduction"], higher=True)
    write_json(args.output.with_suffix(".json"), {
        "protocol": data["protocol"], "task_protocol": tasks.get("protocol"), "points": points,
        "frontiers": fronts, "tradeoffs": comparisons, "paired_ppl_vs_h2_diagonal_or_bf16": paired,
        "paired_ppl_vs_mxt2_h2": relative, "paired_qat_vs_parent_ptq": adaptation})
    fig, axes = plt.subplots(2, len(metrics), figsize=(6.5 * len(metrics), 8), squeeze=False, layout="constrained")
    fig.suptitle("Qwen3.5-4B-Base  |  Quality versus packed model size", fontsize=14)
    for ax, metric in zip(axes[0], metrics):
        zoom = axes[1][metrics.index(metric)]
        for panel in (ax, zoom):
            indexed = {p["name"]: p for p in points}
            curve = [indexed[name] for name in fronts[metric]]
            panel.plot([p["archive_bpw"] for p in curve], [p["perplexity"][metric] for p in curve],
                       lw=1.4, color="#27747c", alpha=.8, label="Exact archive frontier")
            measurements = sorted(points, key=lambda point: point["name"] in fronts[metric])
            for p in measurements:
                name, x, y = p["name"], p["archive_bpw"], p["perplexity"][metric]
                active = name in fronts[metric]
                panel.scatter(x, y, s=26 if active else 19,
                              marker="D" if p["treatment"] == "qat" else "o",
                              color="#27747c" if active else "0.56", alpha=.9 if active else .4)
            panel.set(xlabel="Actual archive bits per weight", ylabel="Perplexity", yscale="log")
            panel.grid(alpha=.18)
        title = {"c4": "C4", "wikitext2": "WikiText-2"}.get(metric, metric)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper right")
        ax.margins(x=.12)
        zoom.set_title(f"{title}  |  low-bit detail")
        zoom.set(xlim=(1.79, 2.98), ylim=(15, 740))
        for p in points:
            name = p["name"]
            label = LABELED.get(name)
            if label is None:
                continue
            x, y = p["archive_bpw"], p["perplexity"][metric]
            if name in {"bf16", "mxfp4", "mxt2-h2-cb-frequency", "mxq-2.6-rsqrt8"}:
                offset = (-7, 10) if name == "bf16" else (8, 9 if name == "mxfp4" else 3)
                ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                            ha="right" if name == "bf16" else "left", fontsize=8)
            if 1.79 < x < 2.98 and 15 < y < 740:
                offsets = {"mxt-h2-diagonal": (-16, 15), "mxt2-da2": (34, 21),
                           "mxt2-h2-cb-frequency": (22, -6), "mxt-h2.3": (7, 8),
                           "mxq-2.5": (-15, 23), "mxq-2.6": (19, 5), "mxq-2.6-rsqrt8": (19, -10)}
                dx, dy = offsets.get(name, (6, 4))
                zoom.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                              arrowprops={"arrowstyle": "-", "lw": .55, "color": ".5"})
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    if any(p["kl"] is not None for p in points):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        plots = [
            ("archive_bpw", "kl", "Archive bits per weight", "KL divergence"),
            ("archive_bpw", "mmlu_accuracy", "Archive bits per weight", "MMLU accuracy"),
            ("quantization_seconds", "wikitext2_ppl_reduction", "Quantization wall seconds",
             "WikiText-2 PPL reduction vs original H2"),
            ("scale_groups_per_40", "wikitext2", "Effective scale groups per 40 weights", "WikiText-2 perplexity"),
        ]
        for ax, (xkey, ykey, xlabel, ylabel) in zip(axes.flat, plots, strict=True):
            data_points = [(p, p[xkey], p.get(ykey, p["perplexity"].get(ykey))) for p in points]
            present = [(p, a, b) for p, a, b in data_points if a is not None and b is not None]
            for p, a, b in present:
                vector = p["vector_lookups_per_40"] > 0
                ax.scatter(a, b, marker="s" if vector else "o", color="#873359" if vector else "#27747c", alpha=.7)
                if ykey == "mmlu_accuracy" and isinstance(p["mmlu_stderr"], (float, int)):
                    ax.errorbar(a, b, yerr=1.96*p["mmlu_stderr"], color=".4", linewidth=.7, capsize=2)
                if p["name"] in {"mxt2-h2-cb-frequency", "mxq-2.6-rsqrt8", "mxfp4", "bf16"}:
                    label = LABELED[p["name"]]
                    ax.annotate(label, (a, b), xytext=(3, 5), textcoords="offset points", fontsize=8)
            if not present:
                ax.text(.5, .5, "No matched measurements", ha="center", transform=ax.transAxes)
            if ykey == "wikitext2":
                ax.set_yscale("log")
            if xkey == "quantization_seconds":
                ax.set_xscale("log")
            if ykey in {"mmlu_accuracy", "wikitext2_ppl_reduction"}:
                ax.yaxis.set_major_formatter(PercentFormatter(1.))
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=.2)
        fig.savefig(args.output.with_name(args.output.stem + "-diagnostics.png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
