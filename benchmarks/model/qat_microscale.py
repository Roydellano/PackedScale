"""Adapt all three low-bit MLP projections in one decoder layer."""

import argparse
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
from src.formats.codec import Encoded
from src.training.microscale import FixedBlockScales, apply_mlp
from .checkpoint import load_model, storage_report
from .data import cached_windows
from .evaluate import diagnostics, perplexity
from .overlay import overlay
from .source import MODEL_ID, REVISION, locate
from .student_reconstruct import install, templates

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def cache_mlp(model, index, windows, *, outputs):
    samples = []

    def collect(_module, inputs, output):
        samples.append((output if outputs else inputs[0])[0].detach().cpu())

    def before(module, inputs):
        collect(module, inputs, None)

    mlp = decoder(model).layers[index].mlp
    with (mlp.register_forward_hook(collect) if outputs else mlp.register_forward_pre_hook(before)), torch.inference_mode():
        for window in windows:
            ids = torch.tensor(window[:-1], device=model.device)[None]
            decoder(model)(input_ids=ids, use_cache=False, return_dict=True)
    return torch.cat(samples)


def optimize(formats, activation, x, y, args):
    optimizer = torch.optim.AdamW(formats.parameters(), lr=args.lr, weight_decay=0.)
    initial = [format.scales.detach().clone() for format in formats]
    sampler = np.random.default_rng(args.seed)
    visited = np.zeros(len(x), dtype=bool)
    history = []
    seen = 0
    while seen < args.tokens:
        batch = sampler.integers(len(x), size=min(args.batch, args.tokens-seen))
        seen += len(batch)
        visited[batch] = True
        input_rows = x[batch].to(args.device, dtype=torch.float32)
        target_rows = y[batch].to(args.device, dtype=torch.float32)
        predicted = apply_mlp(input_rows, formats, activation)
        nmse = (predicted-target_rows).square().mean() / target_rows.square().mean().clamp_min(1e-12)
        cosine = (1-F.cosine_similarity(predicted, target_rows, dim=-1)).mean()
        drift = sum((f.scales-anchor).square().mean() for f, anchor in zip(formats, initial, strict=True))
        loss = nmse + .1*cosine + .01*drift
        if seen % (50*args.batch) == 0 or seen in {args.batch, args.tokens}:
            if not torch.isfinite(loss):
                raise ValueError("nonfinite QAT objective")
            history.append({"positions": seen, "loss": float(loss.detach()), "output_nmse": float(nmse.detach())})
            print(f"{seen:,} QAT positions, objective {loss.item():.6f}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"positions": seen, "unique_cached_positions": int(visited.sum()),
            "repeated_positions": seen-int(visited.sum()), "optimizer": "AdamW", "learning_rate": args.lr,
            "weight_decay": 0., "loss_history": history}


def run(args):
    start = perf_counter()
    path = locate(args.model, args.revision)
    manifest = json.loads((args.archive / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] not in {"mxq-2.6", "mxt2-h2-cb"} or manifest["revision"] != args.revision:
        raise ValueError("the archive must be MXQ-2.6 or H2-CB from the pinned training revision")
    entries = {entry["name"]: entry for entry in manifest["tensors"]}
    windows = cached_windows(args.windows, "calibration", args.revision, args.length, None)
    if args.fit_windows + args.holdout_windows > len(windows):
        raise ValueError("QAT fitting and validation windows must be disjoint")
    fitting, heldout = windows[:args.fit_windows], windows[-args.holdout_windows:]
    cuda = args.device.startswith("cuda")
    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.set_float32_matmul_precision("high")
    teacher = load_model(path, args.device)
    if args.layer >= len(decoder(teacher).layers):
        raise ValueError("layer index exceeds model depth")
    targets = cache_mlp(teacher, args.layer, fitting, outputs=True)
    teacher_ppl = perplexity(teacher, heldout)
    _, ref = diagnostics(teacher, heldout, args.positions)
    del teacher
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    student = load_model(args.archive, args.device, archive=True)
    before = perplexity(student, heldout)
    scored_before, _ = diagnostics(student, heldout, args.positions, ref)
    mlp = decoder(student).layers[args.layer].mlp
    prefix = next(name for name, module in student.named_modules() if module is mlp)
    inputs = cache_mlp(student, args.layer, fitting, outputs=False)
    state = torch.nn.ModuleList(FixedBlockScales(templates(args.archive, entries[f"{prefix}.{name}.weight"]),
                                                   args.device) for name in PROJECTIONS)
    trainable = sum(parameter.numel() for parameter in state.parameters())
    training_start = perf_counter()
    training = optimize(state, mlp.act_fn, inputs, targets, args)
    if cuda:
        torch.cuda.synchronize()
    training["seconds"] = perf_counter()-training_start
    changes = {}
    for name, format in zip(PROJECTIONS, state, strict=True):
        serialized = [Encoded.from_bytes(packet.to_bytes()) for packet in format.export()]
        changes[f"{prefix}.{name}.weight"] = (serialized, "qat-mlp-scales")
    del state
    overlay(args.archive, args.destination, {}, whole_tensors=changes)
    del student, mlp
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    exported = load_model(args.destination, args.device, archive=True)
    after = perplexity(exported, heldout)
    scored_after, _ = diagnostics(exported, heldout, args.positions, ref)
    decision = (after["mean_nll"] < before["mean_nll"]
                and scored_after["kl_bf16_to_candidate"] < scored_before["kl_bf16_to_candidate"])
    elapsed = perf_counter()-start
    return {"revision": args.revision, "training": training, "teacher_perplexity": teacher_ppl,
            "heldout_before": before, "heldout_after": after, "diagnostics_before": scored_before,
            "diagnostics_after": scored_after, "improved_both_gates": decision, "trainable_parameters": trainable,
            "trainable_fraction": trainable / manifest["parameter_count"],
            "covered_weight_count": sum(math.prod(entries[key]["shape"]) for key in changes),
            "gpu_wall_hours": elapsed/3600 if cuda else 0.,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(args.device) if cuda else None,
            "cache_bytes": sum(x.numel()*x.element_size() for x in (inputs, targets)), "archive": storage_report(args.destination),
            "seconds": elapsed, "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=31)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fit-windows", type=int, default=32)
    parser.add_argument("--holdout-windows", type=int, default=4)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if (min(args.tokens, args.batch, args.fit_windows, args.holdout_windows, args.length, args.positions) < 1
            or not math.isfinite(args.lr) or args.lr <= 0 or args.layer < 0 or args.destination.exists()):
        parser.error("invalid QAT budget, layer or destination")
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
