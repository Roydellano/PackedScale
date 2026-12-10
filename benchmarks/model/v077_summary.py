"""Build the measured V0.7 quality and storage frontiers from raw evaluations."""

import argparse
import json
import math
import os
from pathlib import Path

from benchmarks.metrics import write_json
from src.formats.scalar import Layout
from .pareto import NOMINAL, tradeoff
from .source import REVISION
from .v071_feasibility import cost
from .v071_frontier import CORPORA, paired_difference, paired_tasks
from .v075 import bf16, mxt
from .v076 import paired_nll


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def compatible(protocol):
    return (protocol.get("revision") == REVISION and protocol.get("ppl_length") == 512
            and protocol.get("wiki_windows") == protocol.get("c4_windows") == 32)


def measured(root):
    records, tasks, archives, long = {}, {}, {}, {}
    for directory in (root / "v06", *(root / f"v07{i}" for i in range(1, 8))):
        for path in sorted(directory.glob("quality*.json")):
            file = read(path)
            protocol = file.get("protocol", {})
            if protocol.get("revision") != REVISION:
                continue
            for label, archive in (name.split("=", 1) for name in protocol.get("archive", [])):
                archives[label] = Path(archive)
            for label, result in file["results"].items():
                if compatible(protocol) and "diagnostics" in result and all(
                        result["perplexity"].get(corpus, {}).get("tokens") == 16384 for corpus in CORPORA):
                    records[label] = result
                if "long_context" in result:
                    long[label] = result["long_context"]
                if result.get("tasks", {}).get("results", {}).get("mmlu", {}).get("sample_len") == 912:
                    tasks[label] = result
    return records, tasks, archives, long


def points_for(records, task_records, archives, decode, experiments):
    rows = []
    training = {Path(run["settings"]["destination"]): run["cuda_wall_hours"] for run in experiments.values()
                if run.get("status") == "complete"}
    for name, record in records.items():
        store = record["storage"]
        perplexity = {c: record["perplexity"][c]["perplexity"] for c in CORPORA}
        scalars = store.get("scalar_metadata", {})
        layout = None
        if "family" in scalars.get("layout", {}):
            layout = Layout(**scalars["layout"])
        archive = archives.get(name)
        active = mxt(archive)["active"] if archive and (archive / "manifest.json").is_file() else {}
        if name == "bf16" and Path(".cache/qwen35-4b-base/config.json").is_file():
            active = bf16(Path(".cache/qwen35-4b-base"))["active"]
        summary = task_records.get(name, {}).get("mmlu", {})
        kind = None
        if layout:
            kind = {("mxq-scalar", "3x7"): "q3", ("mxq-scalar", "6x14"): "q6",
                    ("mx7", "6x17"): "s6", ("mx7", "10x29"): "s10", ("mx7", "16x45"): "s16",
                    ("int3", "direct"): "int3"}.get((layout.family, layout.packing))
        elif name == "d6-f11":
            kind = "flat6"
        nominal = scalars.get("nominal_bpw", NOMINAL.get(name))
        if name.startswith("mxda"):
            nominal = None
        row = {"name": name, "archive_bpw": store["bpw"], "archive_bytes": store["bytes"],
               "coverage": store["coverage"], "nominal_bpw": nominal,
               "active_bytes": active.get("effective_bytes"), "active_bpw": active.get("effective_bpw"),
               "perplexity": perplexity, "mean_ppl": math.sqrt(math.prod(perplexity.values())),
               "ppl_ci95": {c: record["perplexity"][c].get("window_bootstrap_ppl_ci95") for c in CORPORA},
               "mmlu": summary.get("accuracy"), "mmlu_ci95": summary.get("normal_accuracy_ci95"),
               "mmlu_retention": summary.get("raw_retention"),
               "chance_adjusted_retention": summary.get("chance_adjusted_retention"),
               "quantization_seconds": store.get("seconds"), "wall_seconds": record.get("wall_seconds"),
               "qat_gpu_hours": training.get(archive),
               "peak_inference_allocated_bytes": record.get("peak_inference_allocated_bytes"),
               "kl": record["diagnostics"]["kl_bf16_to_candidate"],
               "top1": record["diagnostics"]["top1_agreement"], "top5": record["diagnostics"]["mean_top5_overlap"],
               "generation_agreement": record.get("generation", {}).get("greedy_position_agreement"),
               "decoder_case": kind}
        if row["chance_adjusted_retention"] is not None:
            row["chance_adjusted_retention_per_bpw"] = row["chance_adjusted_retention"]/store["bpw"]
        if layout and layout.group:
            resources = cost(layout)
            row["static_radix_subdivisions_per_weight"] = (resources["serial_digit_extractions_per_word"]
                                                           / resources["digits_per_word"])
        if kind in decode:
            row["decoded_weights_per_second"] = decode[kind]["decoded_weights_per_second"]
        rows.append(row)
    return rows


def external_controls(root):
    details = {}
    inventory = read(root/"v075/inventory.json").get("gguf", {})
    for filename in ("gguf.json", "gguf-mtp-bf16.json"):
        raw = read(root/"v071"/filename)
        if raw.get("protocol", {}).get("revision") != REVISION:
            continue
        for name, record in raw["results"].items():
            if "perplexity" not in record:
                continue
            details[name] = {"perplexity": record["perplexity"], "inventory": inventory.get(name),
                             "runtime": raw["protocol"]["runtime"]}
    historical = read(root/"v071/quality-tasks.json")["results"]
    choice_records = {"bf16": historical["bf16"]}
    for name in ("native-tasks", "native-tasks-iq", "native-generation"):
        raw = read(root/"v075"/f"{name}.json")
        for label, measured in raw.get("results", {}).items():
            task = choice_records.setdefault(label, {"tasks": {"results": {}, "item_scores": {}}})["tasks"]
            task["results"].update(measured["results"])
            task["item_scores"].update(measured["samples"])
    for name, info in paired_tasks(choice_records).items():
        if name in details:
            details[name]["historical_bf16_task_comparison"] = info
    for name in ("native-long", "native-long-iq"):
        for label, measured in read(root/"v075"/f"{name}.json").get("results", {}).items():
            details[label]["long_context"] = measured
    return details


def expanded_statistics(root):
    output = {}
    for filename in ("quality-expanded-tasks", "quality-expanded-mmlu"):
        run = read(root/"v077"/f"{filename}.json")
        if run.get("results"):
            results = run["results"]
            output[filename] = {"limit": run["protocol"]["limit"], "retention": paired_tasks(results)}
            if filename == "quality-expanded-mmlu":
                comparisons = (("d6-f11", "mxt2-h2-cb-frequency"), ("mx7-g24-s4", "mxda32"),
                               ("q5-qat100k", "q5-6x14-g24-s6"), ("q5-qat100k", "mxda26"))
                pairs = []
                for candidate, reference in comparisons:
                    if candidate in results and reference in results:
                        pair = paired_tasks({"bf16": results[reference], candidate: results[candidate]})[candidate]["mmlu"]
                        pairs.append({"candidate": candidate, "reference": reference,
                                      "score_difference": pair["accuracy"] - pair["bf16_accuracy"],
                                      "paired_items": pair.get("paired_items"),
                                      "paired_difference_ci95": pair.get("paired_difference_ci95")})
                output[filename]["paired_candidate_comparisons"] = pairs
    run = read(root/"v077/quality-expanded-perplexity.json")
    if run.get("results"):
        base = run["results"]["bf16"]["perplexity"]
        output["expanded_perplexity"] = {
            name: {c: {"measurement": row["perplexity"][c],
                       "paired_vs_bf16": paired_difference(base[c], row["perplexity"][c])}
                   for c in CORPORA} for name, row in run["results"].items()}
    return output


def adaptation_statistics(experiments):
    complete = {label: run for label, run in experiments.items() if run.get("status") == "complete"}
    initial = complete.get("100K CE + KL")
    if initial is None:
        return {}
    return {
        label: {corpus: paired_nll(initial["post"][corpus], measurement)
                for corpus, measurement in run["post"].items()}
        for label, run in complete.items()
        if run is not initial and run["c4_development_sha256"] == initial["c4_development_sha256"]
    }


def plot(points, fronts, directory):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, PercentFormatter

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
    panels = (("wikitext2", "archive_bpw", "WikiText-2", "Archive BPW", False),
              ("c4", "archive_bpw", "C4", "Archive BPW", False),
              ("mmlu", "archive_bpw", "MMLU (912 items)", "Archive BPW", True),
              ("retention_per_bpw", "archive_bpw", "Chance-adjusted retention per bit", "Archive BPW", False),
              ("active_bytes", "active_bytes", "Active text", "Inference weights (GB)", False),
              ("packing_time", "quantization_seconds", "Packing", "Minutes", False),
              ("training_time", "qat_gpu_hours", "Quantization-aware adaptation", "CUDA-enabled hours", False),
              ("static_decoder", "static_radix_subdivisions_per_weight", "Radix decoding", "Subdivisions per weight", False),
              ("native_decoder", "decoded_weights_per_second", "Standalone CUDA decode", "Billion weights/s", False))
    for ax, (key, axis, title, x_label, percent) in zip(axes.flat, panels, strict=True):
        scale = {"active_bytes": 1e9, "quantization_seconds": 60, "decoded_weights_per_second": 1e9}.get(axis, 1)

        def value(row):
            if key in CORPORA:
                return row["perplexity"][key]
            if key == "mmlu":
                return row.get("mmlu")
            if key == "retention_per_bpw":
                return row.get("chance_adjusted_retention_per_bpw")
            return row["mean_ppl"]

        candidates = [(row, row[axis]/scale, value(row)) for row in points if row.get(axis) is not None
                      and value(row) is not None]
        edge = sorted((x, y) for row, x, y in candidates if row["name"] in fronts[key]["frontier"])
        if edge:
            ax.plot(*zip(*edge), color="#8c939b", lw=1, zorder=0)
        for row, x, y in candidates:
            color = "#136c8a" if row["name"].startswith(("mxda", "mx7-g48", "mx7-g24", "mxq-g", "d6-")) else "#727984"
            ax.scatter(x, y, s=19, color=color, zorder=2)
        ax.set(title=title, xlabel=x_label,
               ylabel="" if key in ("mmlu", "retention_per_bpw") else ("Perplexity" if key in CORPORA else "Mean perplexity"))
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        elif key != "retention_per_bpw":
            ax.set_yscale("log")
        if axis == "archive_bpw":
            ax.set_xscale("log")
            ax.set_xticks([2, 3, 4, 8, 16], ["2", "3", "4", "8", "16"])
            ax.xaxis.set_minor_formatter(NullFormatter())
        if not candidates:
            ax.text(.5, .5, "No matched model-quality measurement", transform=ax.transAxes, ha="center")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "frontiers.png", dpi=170)
    plt.close(fig)


def plot_adaptation(experiments, directory):
    measured = {name: run for name, run in experiments.items() if run.get("status") == "complete"}
    if not measured:
        return
    import matplotlib.pyplot as plt

    parent = next(iter(measured.values()))
    cohorts = list(parent["paired_development"])
    fig, axes = plt.subplots(1, len(cohorts), figsize=(9, 3.8), layout="constrained", squeeze=False)
    for ax, corpus in zip(axes.flat, cohorts, strict=True):
        ax.scatter(0, parent["pre"][corpus]["perplexity"], s=45, label="PTQ parent")
        for label, qat in measured.items():
            ax.scatter(qat["cuda_wall_hours"], qat["post"][corpus]["perplexity"], s=45, label=label)
        ax.set(xlabel="CUDA-enabled hours", ylabel="Development perplexity", title=corpus)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(directory/"adaptation-development.png", dpi=170)
    plt.close(fig)


def native_storage_comparison(points, controls, directory):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, PercentFormatter

    external = []
    for name, record in controls.items():
        inventory = record.get("inventory")
        if not inventory:
            continue
        external.append({"name": name, "active_bytes": inventory["active"]["effective_bytes"],
                         "archive_bpw": inventory["full"]["effective_bpw"], "runtime": "GGUF Vulkan",
                         **{c: record["perplexity"][c]["perplexity"] for c in CORPORA},
                         "mmlu": record.get("historical_bf16_task_comparison", {}).get("mmlu", {}).get("accuracy")})
    combined = [{**p, **p["perplexity"], "runtime": "MXW1 BF16 reconstruction"} for p in points] + external
    fronts = {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for axis, metric in zip(axes, (*CORPORA, "mmlu"), strict=True):
        fronts[metric] = {dimension: tradeoff(combined, lambda p: p.get(dimension), lambda p: p.get(metric),
                                             higher=metric == "mmlu") for dimension in ("archive_bpw", "active_bytes")}
        edge = sorted((r["active_bytes"]/1e9, r[metric]) for r in combined
                      if r["name"] in fronts[metric]["active_bytes"]["frontier"])
        if edge:
            axis.plot(*zip(*edge), color="#9c9ea3", lw=1, zorder=0)
        for row in combined:
            size, score = row["active_bytes"], row.get(metric)
            if size is None or score is None:
                continue
            is_native = row["runtime"] == "GGUF Vulkan"
            axis.scatter(size/1e9, score, marker="^" if is_native else "o",
                         color="#d37643" if is_native else "#136c8a", s=28 if is_native else 16)
        axis.set(title={"wikitext2": "WikiText-2", "c4": "C4", "mmlu": "MMLU (912 items)"}[metric],
                 xlabel="Active text weights (GB)", xscale="log")
        axis.set_xticks([1, 1.5, 2.2, 4, 8], ["1", "1.5", "2.2", "4", "8"])
        axis.xaxis.set_minor_formatter(NullFormatter())
        if metric == "mmlu":
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            axis.set(yscale="log", ylabel="Perplexity", ylim=(9, 150))
            axis.set_yticks([10, 20, 40, 80, 150], ["10", "20", "40", "80", "150"])
            axis.yaxis.set_minor_formatter(NullFormatter())
        axis.grid(axis="y", alpha=.2)
    legend = [plt.Line2D([], [], marker=shape, color=color, linestyle="", label=label)
              for shape, color, label in (("o", "#136c8a", "BF16 reference execution"), ("^", "#d37643", "GGUF Vulkan"))]
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(directory/"native-active-frontiers.png", dpi=170)
    plt.close(fig)
    return fronts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results
    directory = root / "v077"
    records, tasks, archives, long = measured(root)
    retention = paired_tasks(tasks)
    experiments = {"100K CE + KL": read(root/"v076/qat.json"), "100K CE only": read(root/"v076/qat-ce.json"),
                   "500K CE + KL": read(root/"v076/qat-500k.json")}
    points = points_for(records, retention, archives, read(directory/"decoder.json").get("cases", {}), experiments)
    archive_bpw = lambda p: p["archive_bpw"]
    fronts = {c: tradeoff(points, archive_bpw, lambda p: p["perplexity"][c]) for c in CORPORA}
    fronts["mmlu"] = tradeoff(points, archive_bpw, lambda p: p["mmlu"], higher=True)
    fronts["retention_per_bpw"] = tradeoff(points, archive_bpw,
                                          lambda p: p.get("chance_adjusted_retention_per_bpw"), higher=True)
    for name, axis in (("active_bytes", "active_bytes"), ("packing_time", "quantization_seconds"),
                       ("training_time", "qat_gpu_hours"), ("static_decoder", "static_radix_subdivisions_per_weight")):
        fronts[name] = tradeoff(points, lambda p: p.get(axis), lambda p: p["mean_ppl"])
    fronts["native_decoder"] = tradeoff(points, lambda p: (1/p["decoded_weights_per_second"]
                                                           if "decoded_weights_per_second" in p else None),
                                        lambda p: p["mean_ppl"])
    comparisons = {"mx7-g48-s8": ("mx7-g80-learned", "mx7-g80-repack", "mxfp4"),
                   "mx7-g24-s4": ("mx7-g80-repack", "int3-g40", "mx7-g48-s8", "mxda32", "mxfp4"),
                   "mxq-g12-s4": ("q5-6x14-g24-s6", "mxq-g18-s4"),
                   "mxq-g30-s6": ("q5-6x14-g24-s6",), "d6-f11": ("mxt2-h2-cb-frequency",)}
    comparisons.update({n: ("mxfp4", "mx7-g80-repack", "q5-6x14-g24-s6")
                        for n in ("mxda26", "mxda28", "mxda30", "mxda32")})
    comparisons["mxda-layer28"] = ("mxda28", "mxda30", "q5-6x14-g24-s6")
    comparisons["q5-qat100k"] = ("q5-6x14-g24-s6", "mxda26")
    comparisons["q5-qat500k"] = ("q5-qat100k", "q5-6x14-g24-s6", "mxda26")
    paired = {label: {base: {c: paired_difference(records[base]["perplexity"][c], records[label]["perplexity"][c])
                            for c in CORPORA} for base in competitors if base in records}
              for label, competitors in comparisons.items() if label in records}
    controls = external_controls(root)
    plot(points, fronts, directory)
    plot_adaptation(experiments, directory)
    combined = native_storage_comparison(points, controls, directory)
    write_json(directory/"frontiers.json", {"revision": REVISION, "points": points, "frontiers": fronts,
                                             "paired_perplexity": paired, "matched_task_retention": retention,
                                             "long_context": long, "external_native_controls": controls,
                                             "frontiers_with_native_controls": combined,
                                             "expanded_validation": expanded_statistics(root),
                                             "qat_finalist": read(directory/"qat-finalist.json"),
                                             "adaptation_vs_initial_100k": adaptation_statistics(experiments),
                                             "adaptation_development": {k: r["paired_development"] for k, r in experiments.items()
                                                                        if r.get("status") == "complete"}})


if __name__ == "__main__":
    main()
