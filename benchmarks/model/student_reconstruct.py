"""Refit coordinated projections on quantized student inputs behind a quality gate."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.metrics import write_json
from src.calibration.diagonal import decoder
from src.formats.codec import Encoded, dequantize, quantize
from src.formats.second_gen import vector_table
from .analyze import select_ratio
from .checkpoint import load_model, storage_report
from .data import cached_windows
from .evaluate import perplexity
from .overlay import overlay
from .source import MODEL_ID, REVISION, Snapshot, locate


def capture(model, index, suffixes, windows, positions, *, projections=False):
    layer = decoder(model).layers[index]
    records = []
    with ExitStack() as stack, torch.inference_mode():
        local = {}

        def linear(key):
            def hook(_module, inputs, output):
                x, y = inputs[0][0], output[0]
                ids = torch.linspace(0, len(x) - 1, min(positions, len(x)), device=x.device).long()
                local[key] = (x[ids].float().cpu(), y[ids].float().cpu())
            return hook

        def residual(_module, inputs, output):
            output = output[0] if isinstance(output, (tuple, list)) else output
            local["layer_input"] = inputs[0][0, -positions:].float().cpu()
            local["layer_output"] = output[0, -positions:].float().cpu()

        if projections:
            for name in suffixes:
                stack.callback(layer.get_submodule(name).register_forward_hook(linear(name)).remove)
        stack.callback(layer.register_forward_hook(residual).remove)
        for window in windows:
            local.clear()
            ids = torch.tensor(window[:-1], device=model.device)[None]
            states = decoder(model)(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            if not projections:
                local["logits"] = model.get_output_embeddings()(states[0, -positions:]).float().cpu()
            records.append(dict(local))
    return records


def score(actual, expected):
    x, y = [torch.cat([row["layer_output"] for row in cohort]) for cohort in (actual, expected)]
    a, b = [torch.cat([row["layer_output"] - row["layer_input"] for row in cohort])
            for cohort in (actual, expected)]
    p = torch.cat([row["logits"] for row in expected]).log_softmax(-1)
    q = torch.cat([row["logits"] for row in actual]).log_softmax(-1)
    return {"output_nmse": ((x-y).square().sum() / y.square().sum().clamp_min(1e-12)).item(),
            "residual_nmse": ((a-b).square().sum() / b.square().sum().clamp_min(1e-12)).item(),
            "cosine_error": 1 - F.cosine_similarity(x, y).mean().item(),
            "kl": max(0., (p.exp() * (p-q)).sum(-1).mean().item())}


def templates(archive, entry):
    with (archive / "weights.bin").open("rb") as stream:
        stream.seek(entry["offset"])
        packets = [Encoded.from_bytes(stream.read(length)) for length in entry["parts"]]
    if "vector_table" in entry:
        pointer = entry["vector_table"]
        with (archive / "codebooks.bin").open("rb") as stream:
            stream.seek(pointer["offset"])
            dictionary = stream.read(pointer["bytes"])
        packets = [replace(packet, vectors=dictionary) for packet in packets]
    return packets


def fit_projection(tensor, templates, x, y, strategy, args, adaptive):
    diagonal = x.square().mean(0).numpy()
    ridge = None
    if strategy == "ridge":
        gram = x @ x.T
        damping = max(gram.diagonal().mean().item() * args.damping, 1e-12)
        gram.diagonal().add_(damping)
        ridge = torch.linalg.cholesky(gram)
    packets = []
    first = 0
    squared_error = energy = 0.
    for previous in templates:
        end = first + previous.shape[0]
        source = tensor[first:end].float()
        target = source
        if ridge is not None:
            residual = y[:, first:end] - x @ source.T
            target = source + (x.T @ torch.cholesky_solve(residual, ridge)).T
        values = target.numpy()
        book = vector_table(previous) if previous.vectors else None
        kwargs = dict(scale=previous.scale, learned=previous.learned or None,
                      vector_book=book, profile=previous.profile, mode_tile=adaptive.get("mode_tile", 1),
                      complexity=adaptive.get("complexity_weight", 0.))
        ratio = previous.ratio
        if previous.per_channel:
            ratio = select_ratio(values, previous.format, device=args.device, importance=diagonal,
                                 scope="channel", group=previous.ratio_group, **kwargs)
        packet = quantize(values, previous.format, ratio=ratio, ratio_group=previous.ratio_group,
                          importance=diagonal, global_scale=previous.global_scale, device=args.device,
                          method=args.method, **kwargs)
        decoded = torch.from_numpy(dequantize(packet, dtype=np.float32))
        squared_error += (decoded-source).square().sum().item()
        energy += source.square().sum().item()
        packets.append(packet)
        first = end
    return packets, squared_error, energy


@torch.no_grad()
def install(parameter, packets):
    rows = parameter.reshape(len(parameter), -1)
    first = 0
    for packet in packets:
        end = first + packet.shape[0]
        rows[first:end].copy_(torch.from_numpy(dequantize(packet, dtype=np.float32)))
        first = end


def run(args):
    start = perf_counter()
    model_path = locate(args.model, args.revision)
    manifest = json.loads((args.archive / "manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != args.revision:
        raise ValueError("source and archive revision differ")
    entries = {entry["name"]: entry for entry in manifest["tensors"]}
    windows = cached_windows(args.windows, "calibration", args.revision, args.length, None)
    if args.fit_windows + args.holdout_windows > len(windows):
        raise ValueError("calibration and held-out windows must be disjoint")
    fitting, heldout = windows[:args.fit_windows], windows[-args.holdout_windows:]
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    teacher = load_model(model_path, args.device)
    if max(args.layers) >= len(decoder(teacher).layers):
        raise ValueError("decoder layer index is out of bounds")
    targets = {}
    for index in args.layers:
        fit = capture(teacher, index, args.projection, fitting, args.fit_positions, projections=True)
        hold = capture(teacher, index, args.projection, heldout, args.holdout_positions)
        targets[index] = (fit, hold)
    del teacher
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    student = load_model(args.archive, args.device, archive=True)
    replacements = {}
    records = []
    current_ppl = perplexity(student, heldout)
    with Snapshot(model_path) as snapshot:
        layer_names = {id(module): name for name, module in student.named_modules()}
        for index in args.layers:
            print(f"Refitting decoder layer {index}", flush=True)
            teacher_fit, teacher_hold = targets.pop(index)
            layer = decoder(student).layers[index]
            inputs = capture(student, index, args.projection, fitting, args.fit_positions, projections=True)
            baseline = score(capture(student, index, args.projection, heldout, args.holdout_positions), teacher_hold)
            specs = {}
            for suffix in args.projection:
                key = f"{layer_names[id(layer)]}.{suffix}.weight"
                specs[suffix] = (key, layer.get_submodule(suffix).weight, templates(args.archive, entries[key]))
            reference = {}
            for key, _, previous in specs.values():
                first = 0
                error = energy = 0.
                for packet in previous:
                    end = first + packet.shape[0]
                    full = snapshot.tensors[key][first:end].float().numpy()
                    error += float(np.square(dequantize(packet)-full).sum())
                    energy += float(np.square(full).sum())
                    first = end
                reference[key] = (error, energy)
            base_error, energy = [sum(stats[i] for stats in reference.values()) for i in range(2)]
            baseline["weight_nmse"] = base_error / energy
            attempts = {}
            best = None
            for strategy in args.strategy:
                candidates = {}
                total_error = 0.
                for suffix, (key, parameter, previous) in specs.items():
                    x = torch.cat([row[suffix][0] for row in inputs])
                    y = torch.cat([row[suffix][1] for row in teacher_fit])
                    packets, error, _ = fit_projection(snapshot.tensors[key], previous, x, y, strategy,
                                                       args, manifest.get("adaptive", {}))
                    install(parameter, packets)
                    candidates[key] = (packets, f"student-{strategy}")
                    total_error += error
                metrics = score(capture(student, index, args.projection, heldout, args.holdout_positions), teacher_hold)
                metrics["weight_nmse"] = total_error / energy
                loss = sum(args.loss_weights[i] * metrics[key] for i, key in enumerate(LOSS_COMPONENTS))
                unmodified = sum(args.loss_weights[i] * baseline[key] for i, key in enumerate(LOSS_COMPONENTS))
                ppl = perplexity(student, heldout)
                passes = (math.isfinite(loss) and loss < unmodified and metrics["output_nmse"] <= baseline["output_nmse"]
                          and ppl["mean_nll"] <= current_ppl["mean_nll"])
                attempts[strategy] = {**metrics, "objective": loss, "perplexity": ppl, "passes": passes}
                if passes and (best is None or loss < best[0]):
                    best = (loss, strategy, candidates, ppl)
                for _, parameter, previous in specs.values():
                    install(parameter, previous)
            decisions = {"layer": index, "baseline": baseline, "baseline_perplexity": current_ppl,
                         "attempts": attempts, "selected": best[1] if best else None}
            if best:
                _, _, candidates, current_ppl = best
                for key, parameter, _ in specs.values():
                    install(parameter, candidates[key][0])
                replacements.update(candidates)
            records.append(decisions)
    exported = None
    if replacements:
        overlay(args.archive, args.destination, {}, whole_tensors=replacements)
        exported = storage_report(args.destination)
    return {"revision": args.revision, "layers": records, "accepted_tensors": list(replacements),
            "starting_storage": {key: manifest[key] for key in ("quantized_parameters", "quantized_coverage")},
            "exported_storage": exported, "elapsed_seconds": perf_counter() - start,
            "gpu_wall_hours": (perf_counter() - start) / 3600 if cuda else 0.,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if cuda else None,
            "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}


LOSS_COMPONENTS = ("weight_nmse", "output_nmse", "residual_nmse", "kl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--projection", action="append")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", choices=("fast", "exact"), default="fast")
    parser.add_argument("--fit-windows", type=int, default=4)
    parser.add_argument("--holdout-windows", type=int, default=4)
    parser.add_argument("--fit-positions", type=int, default=24)
    parser.add_argument("--holdout-positions", type=int, default=8)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--damping", type=float, default=.2)
    parser.add_argument("--strategy", choices=("diagonal", "ridge"), nargs="+", default=["diagonal", "ridge"])
    parser.add_argument("--loss-weights", type=float, nargs=4, default=[.05, 1., .1, .1], metavar=("WEIGHT","OUTPUT","RESIDUAL","KL"))
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.layers != sorted(set(args.layers)) or min(args.layers) < 0:
        parser.error("layers must be sorted, unique, nonnegative indices")
    if (min(args.length, args.fit_windows, args.holdout_windows, args.fit_positions, args.holdout_positions) < 1
            or not math.isfinite(args.damping) or args.damping <= 0
            or not all(math.isfinite(w) and w >= 0 for w in args.loss_weights) or not any(args.loss_weights)):
        parser.error("window counts and damping must be positive, and at least one loss must be weighted")
    if args.destination.exists():
        parser.error("destination already exists")
    args.projection = args.projection or ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
