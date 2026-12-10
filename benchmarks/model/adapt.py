"""Run budgeted QAT and output reconstruction on selected real projection rows."""

import argparse
import gc
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize, quantize
from src.formats.scales import SCALE_NAMES
from src.quantization.transforms import transform
from src.training.projection import train_rows
from .checkpoint import load_model, storage_report
from .data import cached_windows
from .evaluate import diagnostics, perplexity
from .hessian import DEFAULT_PROJECTION, collect_inputs
from .source import MODEL_ID, REVISION, locate


def collect_projection(model, name, windows):
    import torch

    module = model.get_submodule(name)
    if not isinstance(module, torch.nn.Linear):
        raise ValueError("projection repair requires a linear operator")
    parts = []

    def gather(_, x):
        parts.append(x.detach().reshape(-1, x.shape[-1]).cpu())

    collect_inputs(model, {name: module}, windows, gather)
    if not parts:
        raise ValueError("the text model did not exercise the selected operator")
    return torch.cat(parts, dim=0)


def collect_layer_output(model, projection, windows, rows):
    import torch

    layer = model.get_submodule(projection.removesuffix(".mlp.down_proj"))
    saved = []

    def capture(module, inputs, output):
        if isinstance(output, (list, tuple)):
            output = output[0]
        saved.append(output[0, :, rows].cpu())

    hook = layer.register_forward_hook(capture)
    try:
        inputs = collect_projection(model, projection, windows)
    finally:
        hook.remove()
    return inputs, torch.cat(saved, dim=0)


def transform_probe(weight, fit_inputs, eval_inputs, args):
    import torch

    original = weight.to(args.device, dtype=torch.float32)
    calibration = fit_inputs.to(args.device, dtype=torch.float32)
    x = eval_inputs.to(args.device, dtype=torch.float32)
    target = x @ original.T
    energy = target.square().sum().item()
    results = {}
    for kind in ("identity", "hadamard", "orthogonal", "permutation", "activation-grouping"):
        if kind == "identity":
            transformed_weight, transformed_fit, transformed_eval = original, calibration, x
            costs = {}
        else:
            apply, costs = transform(kind, x.shape[-1], block=args.transform_width, seed=args.seed,
                                     importance=calibration.square().mean(dim=0).cpu().numpy())
            transformed_weight, transformed_fit, transformed_eval = apply(original), apply(calibration), apply(x)
        rotated = transformed_eval @ transformed_weight.T
        abs_error = (rotated - target).abs().max().item()
        torch.testing.assert_close(rotated, target, rtol=1e-3, atol=1e-4)
        packet = quantize(transformed_weight.cpu().numpy(), importance=transformed_fit.square().mean(dim=0).cpu().numpy(), method="fast")
        stored = torch.from_numpy(dequantize(packet, dtype=np.float32)).to(args.device)
        error = (transformed_eval @ stored.T - target).square().sum().item()
        results[kind] = {"unquantized_max_absolute_error": abs_error, "held_out_output_nmse": error / energy,
                         "packed_projection_bytes": len(packet.to_bytes()), **costs}
    return results


def run(args, source, training, evaluation):
    import torch

    start = perf_counter()
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats(args.device)
    teacher = load_model(source, args.device)
    module = teacher.get_submodule(args.projection)
    rows = np.linspace(0, module.out_features - 1, min(args.rows, module.out_features), dtype=int)
    original = module.weight.detach()[rows].cpu().clone()
    del module
    teacher_layer = None
    if args.residual_target:
        teacher_inputs, teacher_layer = collect_layer_output(teacher, args.projection, training, rows)
    else:
        teacher_inputs = collect_projection(teacher, args.projection, training)
    teacher_eval = collect_projection(teacher, args.projection, evaluation) if args.transforms else None
    bf16 = perplexity(teacher, evaluation)
    _, reference = diagnostics(teacher, evaluation, args.positions)
    del teacher
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    transforms = transform_probe(original, teacher_inputs, teacher_eval, args) if args.transforms else None
    model = load_model(args.archive, args.device, archive=True)
    original_ptq = perplexity(model, evaluation)
    ptq_scores, _ = diagnostics(model, evaluation, args.positions, reference)
    targets = None
    if args.residual_target:
        student_inputs, student_layer = collect_layer_output(model, args.projection, training, rows)
        weight = model.get_submodule(args.projection).weight.detach()[rows].float().cpu()
        targets = teacher_layer.float() - student_layer.float() + student_inputs.float() @ weight.T
    else:
        student_inputs = (collect_projection(model, args.projection, training) if args.student_inputs else teacher_inputs)
    module = model.get_submodule(args.projection)
    row_ids = torch.as_tensor(rows, device=model.device)
    previous = module.weight.detach()[row_ids].clone()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "rows": rows.tolist(), "teacher_ppl": bf16, "reference_archive_ppl": original_ptq,
              "reference_archive_diagnostics": ptq_scores, "cache_bytes": teacher_inputs.numel() * teacher_inputs.element_size()
              + (student_inputs.numel() * student_inputs.element_size() if args.student_inputs or args.residual_target else 0)
              + (targets.numel() * targets.element_size() if targets is not None else 0),
              "transforms": transforms, "storage": storage_report(args.archive), "stages": {}}
    packet = None
    try:
        for stage in args.stages:
            stage_start = perf_counter()
            packet, info = train_rows(original, teacher_inputs, student_inputs, codec=args.codec, stage=stage,
                                      device=args.device, steps=args.steps, batch=args.batch, lr=args.lr,
                                      refresh=args.refresh, mix=args.mix, seed=args.seed,
                                      coefficients=args.loss, initial=packet, scale=args.scale, ratio=args.ratio,
                                      train_ratio=args.train_ratio, target_values=targets)
            path = args.output / f"{stage}.mxw"
            path.write_bytes(packet.to_bytes())
            reconstructed = dequantize(Encoded.from_bytes(path.read_bytes()), dtype=np.float32)
            with torch.no_grad():
                module.weight.index_copy_(0, row_ids, torch.from_numpy(reconstructed).to(module.weight))
                ppl = perplexity(model, evaluation)
                agreement, _ = diagnostics(model, evaluation, args.positions, reference)
            elapsed = perf_counter() - stage_start
            result["stages"][stage] = {**info, "ppl": ppl, "diagnostics": agreement, "seconds": elapsed,
                                      "seconds_including_teacher_and_student": perf_counter() - start,
                                      "gpu_hours_including_setup": (perf_counter() - start) / 3600 if gpu else 0.,
                                      "mxw_bytes": path.stat().st_size, "effective_projection_bpw": path.stat().st_size * 8 / math.prod(packet.shape),
                                      "replaced_parameters": int(np.prod(packet.shape)),
                                      "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if gpu else None}
            write_json(args.output / "results.json", result)
            print(f"{stage} {ppl['perplexity']:.5g} PPL over {ppl['tokens']} held-out tokens", flush=True)
    finally:
        with torch.no_grad():
            module.weight.index_copy_(0, row_ids, previous)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection", default=DEFAULT_PROJECTION)
    parser.add_argument("--stages", nargs="+", choices=("scale", "latent"), default=["scale", "latent"])
    parser.add_argument("--codec", choices=("mxt-h2", "mxt-10", "t158-opt", "t158-absmean"), default="mxt-h2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--positions", type=int, default=4)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--refresh", type=int, default=8)
    parser.add_argument("--mix", type=float, default=1., help="initial quantized fraction in latent training")
    parser.add_argument("--loss", type=float, nargs=3, default=(.02, 1., .1))
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--student-inputs", action="store_true")
    parser.add_argument("--residual-target", action="store_true", help="match the decoder residual after an MLP down projection")
    parser.add_argument("--scale", choices=SCALE_NAMES, default="e4m4")
    parser.add_argument("--ratio", type=float, default=2.)
    parser.add_argument("--train-ratio", action="store_true")
    parser.add_argument("--transforms", action="store_true")
    parser.add_argument("--transform-width", type=int, default=64)
    args = parser.parse_args()
    if (min(args.positions, args.rows, args.count, args.eval_count, args.steps, args.batch, args.length, args.refresh) < 1
            or args.lr <= 0 or not 0 <= args.mix <= 1 or any(a < 0 for a in args.loss)
            or ("scale" in args.stages and args.codec != "mxt-h2") or len(set(args.stages)) != len(args.stages)
            or args.ratio < 1 or args.ratio > 8 or (args.residual_target and not args.projection.endswith(".mlp.down_proj"))):
        parser.error("invalid training configuration or unsupported scale-only codec")
    source = locate(args.model, args.revision)
    training = cached_windows(args.calibration, "calibration", args.revision, args.length, args.count)
    evaluation = cached_windows(args.evaluation, "wikitext2", args.revision, args.length, args.eval_count)
    run(args, source, training, evaluation)


if __name__ == "__main__":
    main()
