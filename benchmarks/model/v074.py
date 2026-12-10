"""Evaluate sensitivity interventions and produce byte-budgeted tensor allocations."""

import argparse
import gc
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from .checkpoint import load_model, read_tensor, storage_report
from .data import cached_windows
from .evaluate import diagnostics, perplexity
from .mxda import Inventory, active, allocate, component, score
from .source import REVISION, Snapshot, layer_index
from .v071 import CALIBRATION
from .vector_books import load_diagonal

DEFAULT_TIERS = {
    "quinary24": "checkpoints/v071-q5-6x14-g24-s6",
    "quinary18": "checkpoints/v073-mxq-g18-s4",
    "quinary45": "checkpoints/v071-q5-3x7-g45-s8",
    "septenary48": "checkpoints/v073-mx7-g48-s8",
    "septenary80": "checkpoints/v073-mx7-g80-repack",
    "integer3": "checkpoints/v071-int3-g40",
    "mxfp4": "checkpoints/mxfp4",
}
PROFILES = {"da26": 2.65, "da28": 2.85, "da30": 3.05, "da32": 3.25}
GROUPS = ("embedding", "linear-attention", "full-attention", "gate_proj", "up_proj", "down_proj")


def install(model, inventory, label, names):
    import torch

    state = model.state_dict(keep_vars=True)
    with (inventory.paths[label] / "weights.bin").open("rb") as stream, torch.no_grad():
        for name in names:
            if name not in state:
                continue
            value = read_tensor(stream, inventory.entries[label][name])
            state[name].copy_(value)


def dev_windows(args):
    windows = cached_windows(args.dev, "calibration", REVISION, 512, 128)
    return [windows[int(i)][:args.length+1] for i in np.linspace(16, 112, args.windows)]


def interventions(inventory, windows, names, args):
    import torch

    result = {}
    for base, substitute, direction in (("quinary24", "septenary48", "reverse"), ("mxfp4", "quinary24", "forward")):
        if direction == "forward" and args.reverse_only:
            continue
        torch.cuda.reset_peak_memory_stats()
        model = load_model(inventory.paths[base], "cuda", archive=True)
        baseline = perplexity(model, windows, bootstrap=300)
        _, reference = diagnostics(model, windows, min(4, args.length))
        trials = {}
        for group in (*GROUPS, "last-four"):
            selected = [n for n in names if active(n) and
                        ((layer_index(n) or 0) >= 28 if group == "last-four" else component(n) == group)]
            if not selected:
                continue
            started = perf_counter()
            install(model, inventory, substitute, selected)
            values = perplexity(model, windows, bootstrap=300)
            trace, _ = diagnostics(model, windows, min(4, args.length), reference)
            install(model, inventory, base, selected)
            delta = sum(inventory.entries[substitute][n]["bytes"] - inventory.entries[base][n]["bytes"]
                        for n in selected)
            trials[group] = {"tensors": len(selected), "payload_delta": delta, "quality": values, "diagnostics": trace,
                             "nll_change": values["mean_nll"] - baseline["mean_nll"],
                             "seconds": perf_counter() - started}
            print(f"{direction} {group}: {trials[group]['nll_change']:+.4f} NLL", flush=True)
        result[direction] = {"base": base, "substitute": substitute, "baseline": baseline, "interventions": trials,
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        del model, reference
        gc.collect()
        torch.cuda.empty_cache()
    return result


def priorities(sensitivity, scores):
    reverse = sensitivity["reverse"]["interventions"]
    rates = {group: max(0., -trial["nll_change"]) / max(trial["payload_delta"], 1)
             for group, trial in reverse.items()}
    normal = np.median([rate for rate in rates.values() if rate]) if any(rates.values()) else 1.
    weights = {}
    for name in scores:
        factor = rates.get(component(name), normal) / normal
        if (layer_index(name) or 0) >= 28:
            factor = (factor + rates.get("last-four", normal) / normal) / 2
        weights[name] = float(np.clip(factor, .25, 4.)) if active(name) else .025
    return weights


def evaluate_development(destination, windows):
    import torch

    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(destination, "cuda", archive=True)
    result = perplexity(model, windows, bootstrap=600)
    result.update(seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_compose(inventory, scores, sensitivity, args, windows):
    totals = (json.loads(args.output.read_text(encoding="utf-8"))["profiles"]
              if args.output.is_file() else {})
    importance = priorities(sensitivity, scores)
    # Existing uniform archives are immutable. The budget includes assets and exact metadata.
    assets = sum(p.stat().st_size for p in inventory.paths[inventory.base].iterdir()
                 if p.is_file() and p.name not in {"manifest.json", "scalar-codebooks.bin", "weights.bin", "codebooks.bin"})
    count = inventory.reference["parameter_count"]
    nominal_cost = {"quinary18": 1., "quinary24": 2., "quinary45": .8, "septenary48": 2., "septenary80": 3.,
                    "integer3": .5, "mxfp4": 1.}
    for options in scores.values():
        for label, metric in options.items():
            metric["execution_cost"] = nominal_cost[label]
    for profile in args.profiles.split(","):
        budget = int(count * PROFILES[profile] / 8)
        payload = budget - assets - 700_000
        allocation = allocate(scores, payload, granularity="tensor", objective="weighted_nmse", importance=importance)
        destination = Path("checkpoints") / f"v074-{profile}"
        if destination.exists():
            manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            if (manifest["revision"] != REVISION or manifest["objective"] != "sensitivity-nmse"
                    or {item["name"]: item["tier"] for item in manifest["tensors"]} != allocation):
                raise ValueError(f"incompatible existing allocation: {destination}")
            if profile in totals:
                continue
            storage = {**storage_report(destination), "objective": manifest["objective"],
                       "active_text_payload_bytes": manifest["active_text_payload_bytes"]}
        else:
            storage = inventory.compose(allocation, destination, objective="sensitivity-nmse", budget=budget)
        totals[profile] = {"storage": storage, "allocation": allocation,
                           "development": evaluate_development(destination, windows)}
        print(f"{profile} {storage['bpw']:.5f} BPW, {totals[profile]['development']['perplexity']:.3f} dev PPL", flush=True)
        write_json(args.output, {"revision": REVISION, "profiles": totals})
    if not args.skip_controls:
        budget = int(count * PROFILES["da28"] / 8)
        # Match controls to the optimized archive's measured body size.
        profile = totals.get("da28")
        if profile is None:
            raise ValueError("controls require the da28 profile")
        payload = sum(inventory.entries[tier][name]["bytes"] for name, tier in profile["allocation"].items())
        checks = {"random": ("tensor", "random", None, 0.),
                  "equal-layer": ("layer", "equal", None, 0.), "mse": ("tensor", "mse", None, 0.),
                  "diagonal": ("tensor", "weighted_nmse", None, 0.),
                  "family-sensitivity": ("family", "weighted_nmse", importance, 0.),
                  "layer-sensitivity": ("layer", "weighted_nmse", importance, 0.),
                  "decoder-cost": ("tensor", "weighted_nmse", importance, .006)}
        for label, (granularity, goal, priority, cost) in checks.items():
            if label in totals:
                continue
            allocation = allocate(scores, payload, granularity=granularity, objective=goal,
                                  importance=priority, cost_weight=cost)
            with tempfile.TemporaryDirectory(prefix=".mxda-control-", dir="checkpoints") as temp:
                destination = Path(temp) / "archive"
                storage = inventory.compose(allocation, destination, objective=label, budget=budget)
                measured = evaluate_development(destination, windows)
            totals[label] = {"allocation": allocation, "storage": storage, "development": measured}
            print(f"{label} {storage['bpw']:.5f} BPW, {measured['perplexity']:.3f} dev PPL", flush=True)
            write_json(args.output, {"revision": REVISION, "profiles": totals})
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "sensitivity", "compose", "replay-control"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--dev", type=Path, default=Path(".cache/recovery/calibration.json"))
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--scores", type=Path, default=Path("results/v074/scores.json"))
    parser.add_argument("--sensitivity", type=Path, default=Path("results/v074/sensitivity.json"))
    parser.add_argument("--allocations", type=Path, default=Path("results/v074/allocations.json"))
    parser.add_argument("--control")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--profiles", default=",".join(PROFILES))
    parser.add_argument("--reverse-only", action="store_true")
    parser.add_argument("--skip-controls", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    inventory = Inventory(DEFAULT_TIERS)
    if args.stage == "score":
        with Snapshot(args.source) as source:
            result = {"scores": score(inventory, source, load_diagonal(CALIBRATION))}
    elif args.stage == "sensitivity":
        windows = dev_windows(args)
        result = interventions(inventory, windows, inventory.entries[inventory.base], args)
    elif args.stage == "replay-control":
        if not args.control or not args.destination:
            parser.error("replaying a control requires --control and --destination")
        previous = json.loads(args.allocations.read_text(encoding="utf-8"))["profiles"][args.control]
        expected = previous["storage"]["bytes"]
        storage = inventory.compose(previous["allocation"], args.destination, objective=args.control, budget=expected)
        if storage["bytes"] != expected:
            raise ValueError("replayed control has a different archive size")
        result = {"control": args.control, "storage": storage, "development": previous["development"]}
    else:
        windows = dev_windows(args)
        scores = json.loads(args.scores.read_text(encoding="utf-8"))["scores"]
        sensitivity = json.loads(args.sensitivity.read_text(encoding="utf-8"))
        result = {"profiles": run_compose(inventory, scores, sensitivity, args, windows)}
    result.update(revision=REVISION, seconds=perf_counter()-start,
                  settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    write_json(args.output, result)


if __name__ == "__main__":
    main()
