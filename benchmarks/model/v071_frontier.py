"""Build measured V0.7.1 frontiers, paired intervals and task retention."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from benchmarks.metrics import write_json
from src.formats.scalar import Layout
from .pareto import NOMINAL, paired_ppl, tradeoff
from .v071_feasibility import cost

BASELINES = ("bf16", "mxfp8", "mxfp4", "nvfp4", "t158-opt", "mxt-h2-diagonal",
             "mxt2-h2", "mxt2-da2", "mxt2-h2-cb-frequency", "mxt-h2.3", "mxq-2.5", "mxq-2.6-rsqrt8")
CORPORA = ("wikitext2", "c4")
PAIRS = (("i2-g40-s8-r4", "i2-g20-s4-r4"), ("q5-g80-ratio-tensor", "i2-g16-s8-r4"),
         ("mxt2-h2-cb-frequency", "i2-ratio-tensor"), ("mxq-2.6-rsqrt8", "q5-g40-ratio-tensor"),
         ("mxq-2.5", "q5-3x7-g45-s8"), ("mxq-2.6-rsqrt8", "q5-3x7-g45-s8"),
         ("mxq-2.6-rsqrt8", "q5-6x14-g24-s6"), ("q5-3x7-g45-s8", "q5-6x14-g24-s6"),
         ("q5-6x14-g36-s8", "q5-6x14-g24-s6"), ("int3-g40", "mx7-g80-learned"),
         ("int3-g40", "mx7-g20-learned"), ("mx7-g80-learned", "mx7-g20-learned"),
         ("mxfp4", "mx7-g20-learned"), ("mxfp4", "int3-g40"))
TASK_METRICS = {"mmlu": "acc,none", "arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none",
                "gsm8k": "exact_match,strict-match", "humaneval": "pass@1,none"}


def read(directory, name):
    p = directory / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def paired_difference(reference, candidate):
    interval = paired_ppl(reference, candidate, 2000, 1729)
    if interval is None:
        return None
    a = np.asarray(reference["window_losses"])
    b = np.asarray(candidate["window_losses"])
    chosen = np.random.default_rng(1729).integers(len(a), size=(2000, len(a)))
    aa, bb = a[chosen].sum(axis=1), b[chosen].sum(axis=1)
    delta = np.exp(bb[:, 0] / bb[:, 1]) - np.exp(aa[:, 0] / aa[:, 1])
    return {**interval, "ppl_difference": candidate["perplexity"] - reference["perplexity"],
            "paired_difference_ci95": np.quantile(delta, [.025, .975]).tolist()}


def points_for(records):
    points = []
    for name, record in records.items():
        storage = record["storage"]
        new = storage.get("scalar_metadata")
        if new is None and name not in BASELINES:
            continue
        layout = Layout(**new["layout"]) if new else None
        ppl = {key: record["perplexity"][key]["perplexity"] for key in CORPORA}
        reference = name.removesuffix("-diagonal").removesuffix("-rsqrt8")
        if name == "mxt2-h2-cb-frequency":
            reference = "mxt2-h2-cb"
        point = {"name": name, "family": layout.family if layout else "historical",
                 "perplexity": ppl, "mean_ppl": math.sqrt(math.prod(ppl.values())),
                 "nominal_bpw": layout.nominal_bpw if layout else NOMINAL.get(reference, 1.8 if name == "t158-opt" else None),
                 "archive_bpw": storage["bpw"], "archive_bytes": storage["bytes"], "coverage": storage["coverage"],
                 "quantization_seconds": storage.get("seconds"), "inference_wall_seconds": record.get("wall_seconds"),
                 "peak_quantization_allocated": storage.get("peak_quantization_allocated_bytes"),
                 "peak_inference_allocated": record.get("peak_inference_allocated_bytes"),
                 "peak_inference_reserved": record.get("peak_inference_reserved_bytes"),
                 "ci95": {key: record["perplexity"][key].get("window_bootstrap_ppl_ci95") for key in CORPORA},
                 "kl": record["diagnostics"]["kl_bf16_to_candidate"], "top1": record["diagnostics"]["top1_agreement"],
                 "top5": record["diagnostics"]["mean_top5_overlap"],
                 "greedy_position_agreement": record.get("generation", {}).get("greedy_position_agreement"),
                 "last_layer_nmse": list(record["diagnostics"]["layers"].values())[-1]["nmse"]}
        if layout and layout.group:
            point.update(group=layout.group, layout=cost(layout), dictionaries=new)
        elif layout:
            point.update(group=0, dictionaries=new)
        points.append(point)
    return points


def paired_tasks(records):
    bf16 = records.get("bf16", {}).get("tasks", {})
    results = {}
    for label, record in records.items():
        candidate = record.get("tasks", {})
        results[label] = {}
        for task, metric in TASK_METRICS.items():
            a = bf16.get("results", {}).get(task, {}).get(metric)
            b = candidate.get("results", {}).get(task, {}).get(metric)
            if a is None or b is None:
                continue
            pair = []
            chance = []
            for subject, expected in bf16.get("item_scores", {}).items():
                if subject != task and not subject.startswith(task + "_"):
                    continue
                observed = candidate.get("item_scores", {}).get(subject, {})
                if expected.keys() != observed.keys():
                    continue
                for index, scores in expected.items():
                    if metric in scores and metric in observed[index] and scores["prompt_hash"] == observed[index]["prompt_hash"]:
                        pair.append(observed[index][metric] - scores[metric])
                        if task in ("mmlu", "arc_challenge", "hellaswag") and scores["requests"] > 1:
                            chance.append(1 / scores["requests"])
            values = candidate["results"][task]
            if task == "humaneval":
                expected = bf16["results"][task]["individual"]
                observed = values["individual"]
                if expected.keys() == observed.keys():
                    pair = [int(observed[name]) - int(passed) for name, passed in expected.items()]
            entry = {"accuracy": b, "bf16_accuracy": a, "raw_retention": b/a if a else None}
            if chance and a > np.mean(chance):
                entry["chance_level"] = float(np.mean(chance))
                entry["chance_adjusted_retention"] = (b - entry["chance_level"]) / (a - entry["chance_level"])
            if pair:
                sampled = np.random.default_rng(1729).integers(len(pair), size=(2000, len(pair)))
                entry["paired_items"] = len(pair)
                entry["paired_difference_ci95"] = np.quantile(np.asarray(pair)[sampled].mean(axis=1), [.025, .975]).tolist()
            error = values.get(metric.replace(",", "_stderr,", 1))
            if isinstance(error, (float, int)):
                entry["normal_accuracy_ci95"] = [max(0., b - 1.96 * error), min(1., b + 1.96 * error)]
            if task == "humaneval":
                entry["accuracy_ci95"] = values.get("wilson_ci95")
            results[label][task] = entry
    return results


def mmlu_points(points, task_records):
    measured = []
    for point in points:
        record = task_records.get(point["name"], {})
        score = record.get("tasks", {}).get("results", {}).get("mmlu", {})
        if score.get("sample_len") != 912:
            continue
        accuracy = score["acc,none"]
        margin = 1.96 * score["acc_stderr,none"]
        measured.append({"name": point["name"], "family": point["family"], "archive_bpw": point["archive_bpw"],
                         "accuracy": accuracy, "ci95": [max(0., accuracy - margin), min(1., accuracy + margin)]})
    return measured


def plot(points, external, frontiers, local, mmlu, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    color = {"mxi2": "#e06626", "mxq-scalar": "#1261a0", "mx6": "#14937d", "mx7": "#983e65",
             "int3": "#634aa3", "historical": "#555b68"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    ax, group_ax, level_ax, time_ax, cost_ax, scale_ax = axes.flat
    anchor = [r for r in points if r["name"] in frontiers["joint_ppl"]["frontier"] and 1.9 <= r["archive_bpw"] <= 4.65]
    anchor.sort(key=lambda p: p["archive_bpw"])
    ax.plot([p["archive_bpw"] for p in anchor], [p["mean_ppl"] for p in anchor], color="#8c939b", lw=1, zorder=0)
    for row in points:
        c = color[row["family"]]
        y = row["mean_ppl"]
        if 1.9 <= row["archive_bpw"] <= 4.65:
            ax.scatter(row["archive_bpw"], y, s=24, color=c)
        if row.get("group"):
            group_ax.scatter(row["group"], y, s=24, color=c)
            level_ax.scatter(row["layout"]["levels"], y, s=24, color=c)
            time_ax.scatter(row["quantization_seconds"] / 60, y, s=24, color=c)
            cost_ax.scatter(row["layout"]["serial_digit_extractions_per_word"], y, s=24, color=c)
            scale_ax.scatter(row["layout"]["scales_per_4096_weights"], y, s=24, color=c)
    for row in external.values():
        if "perplexity" in row and row["storage"]["archive_bpw"] < 4.65:
            ax.scatter(row["storage"]["archive_bpw"], math.sqrt(math.prod(v["perplexity"] for v in row["perplexity"].values())),
                       marker="x", color="#131921", s=35)
    ax.set_xlim(1.9, 4.65)
    level_ax.set_xticks(range(4, 9))
    for panel, title, xlabel in ((ax, "Matched storage frontier", "Actual archive BPW"),
                                 (group_ax, "Scale granularity", "Weights per scale"),
                                 (level_ax, "Alphabet size", "Independently selectable levels"),
                                 (time_ax, "Encoding cost", "CUDA-enabled packing minutes"),
                                 (cost_ax, "Radix decoding work", "Serial radix subdivisions per word"),
                                 (scale_ax, "Scale decoding work", "Local scales per 4,096 weights")):
        panel.set_title(title, loc="left", fontweight="bold")
        panel.set(xlabel=xlabel, ylabel="Geometric mean perplexity", yscale="log")
        panel.set_ylim(9, 320)
        panel.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
        panel.grid(axis="y", alpha=.2)
        panel.spines[["right", "top"]].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label={"mxq-scalar": "MXQ", "historical": "V0.6"}.get(n, n.upper()))
               for n, c in color.items()]
    handles += [Line2D([], [], marker="x", linestyle="", color="#131921", label="GGUF (separate runtime)")]
    fig.suptitle("Configurations with geometric mean perplexity up to 320")
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "pareto.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, corpus in zip(axes, CORPORA, strict=True):
        packed = sorted((p for p in points if p["name"] in frontiers[corpus]["frontier"]),
                        key=lambda p: p["archive_bpw"])
        ax.plot([p["archive_bpw"] for p in packed], [p["perplexity"][corpus] for p in packed],
                color="#8c939b", lw=1, zorder=0)
        for p in points:
            ax.scatter(p["archive_bpw"], p["perplexity"][corpus], color=color[p["family"]], s=21)
        ax.set(title={"wikitext2": "WikiText-2", "c4": "C4"}[corpus], xlabel="Actual archive BPW",
               ylabel="Perplexity", xscale="log", yscale="log")
        ax.set_xticks([2, 2.5, 3, 4, 8, 16], ["2", "2.5", "3", "4", "8", "16"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.legend(handles=handles[:6], loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(output / "pareto-per-corpus.png", dpi=170)
    plt.close(fig)

    if len(mmlu) > 1:
        fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
        edge = [p for p in mmlu if p["name"] in frontiers["mmlu"]["frontier"]]
        edge.sort(key=lambda p: p["archive_bpw"])
        ax.plot([p["archive_bpw"] for p in edge], [100 * p["accuracy"] for p in edge],
                color="#8c939b", lw=1, zorder=0)
        for p in mmlu:
            y = p["accuracy"]
            lo, hi = p["ci95"]
            ax.errorbar(p["archive_bpw"], y * 100, yerr=[[100 * (y - lo)], [100 * (hi - y)]],
                        fmt="o", markersize=4, capsize=2, color=color[p["family"]])
        ax.set(title="MMLU on the 912-question cohort", xlabel="Actual archive BPW",
               ylabel="Accuracy (%)", xscale="log")
        ax.set_xticks([2, 2.5, 3, 4, 8, 16], ["2", "2.5", "3", "4", "8", "16"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        displayed_families = {p["family"] for p in mmlu}
        labels = [handle for family, handle in zip(color, handles) if family in displayed_families]
        fig.legend(handles=labels, loc="outside lower center", ncol=len(labels), frameon=False)
        fig.savefig(output / "pareto-mmlu.png", dpi=170)
        plt.close(fig)

    if local:
        fig, ax = plt.subplots(figsize=(8.1, 4.5), layout="constrained")
        for row in local:
            ax.scatter(row["sample_serialized_bpw"], row["weighted_nmse"], s=16, color=color[row["family"]], alpha=.7)
        ax.set(xlabel="Actual serialized BPW on sampled rows", ylabel="Activation-weighted NMSE",
               title="Held-out reconstruction screening")
        ax.legend(handles=handles[:5], frameon=False, ncol=3)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
        fig.savefig(output / "reconstruction-pareto.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/v071"))
    args = parser.parse_args()
    quality = read(args.directory, "quality.json")
    records = quality["results"]
    points = points_for(records)
    frontiers = {corpus: tradeoff(points, lambda p: p["archive_bpw"], lambda p: p["perplexity"][corpus]) for corpus in CORPORA}
    frontiers.update(joint_ppl=tradeoff(points, lambda p: p["archive_bpw"], lambda p: p["mean_ppl"]),
                     encoding_cost=tradeoff([p for p in points if p.get("group")], lambda p: p["quantization_seconds"],
                                            lambda p: p["mean_ppl"]),
                     decode_cost=tradeoff([p for p in points if p.get("group")],
                                          lambda p: p["layout"]["serial_digit_extractions_per_word"],
                                          lambda p: p["mean_ppl"]),
                     scale_decode_cost=tradeoff([p for p in points if p.get("group")],
                                                lambda p: p["layout"]["scales_per_4096_weights"],
                                                lambda p: p["mean_ppl"]))
    paired = {f"{candidate} vs {reference}": {corpus: paired_difference(records[reference]["perplexity"][corpus],
                                                                         records[candidate]["perplexity"][corpus])
                                             for corpus in CORPORA} for reference, candidate in PAIRS
              if all(name in records for name in (reference, candidate))}
    local_data = read(args.directory, "screen.json") or read(args.directory, "screen-pilot.json")
    local = [{"name": name, "family": local_data["variants"][name]["layout"]["family"], **v}
             for name, v in local_data.get("summary", {}).get("all", {}).items()]
    local_frontier = tradeoff(local, lambda p: p["sample_serialized_bpw"], lambda p: p["weighted_nmse"])
    external = read(args.directory, "gguf.json").get("results", {})
    external.update(read(args.directory, "gguf-mtp-bf16.json").get("results", {}))
    task_records = read(args.directory, "quality-mmlu.json").get("results", {})
    full_tasks = read(args.directory, "quality-tasks.json")
    task_records.update(full_tasks.get("results", {}))
    tasks = paired_tasks(task_records)
    historical_tasks = read(args.directory.parent / "v06", "quality-tasks-16-humaneval.json")
    history = {}
    protocol_keys = ("revision", "seed", "limit", "length", "batch_size", "task_logits_cache",
                     "generation_max_tokens", "tasks")
    if historical_tasks and full_tasks and all(
        historical_tasks["protocol"].get(key) == full_tasks["protocol"].get(key) for key in protocol_keys
    ):
        history = historical_tasks["results"]
    mmlu = mmlu_points(points, {**history, **task_records})
    frontiers["mmlu"] = tradeoff(mmlu, lambda p: p["archive_bpw"], lambda p: p["accuracy"], higher=True)
    long_records = read(args.directory, "quality-long.json").get("results", {})
    long_paired = {}
    for reference, candidate in PAIRS:
        if reference in long_records and candidate in long_records:
            a = long_records[reference]["long_context"]
            b = long_records[candidate]["long_context"]
            long_paired[f"{candidate} vs {reference}"] = {
                length: paired_difference(a[length], b[length]) for length in sorted(a.keys() & b.keys(), key=int)
            }
    write_json(args.directory / "pareto.json", {"points": points, "frontiers": frontiers, "paired_ppl": paired,
                                              "retention": tasks, "mmlu_points": mmlu, "local_frontier": local_frontier,
                                              "paired_long_context_ppl": long_paired})
    plot(points, external, frontiers, local, mmlu, args.directory)


if __name__ == "__main__":
    main()
