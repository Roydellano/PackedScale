"""Collect real Qwen block Hessians and probe held-out projection reconstruction."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.calibration.diagonal import decoder
from src.formats.codec import dequantize, quantize
from src.quantization.hessian import BLOCK_WIDTHS, covariance_blocks, quantize_hessian, restrict_blocks
from .checkpoint import load_model
from .data import cached_windows
from .source import MODEL_ID, REVISION, locate

DEFAULT_PROJECTION = "model.language_model.layers.3.self_attn.o_proj"


def collect_inputs(model, modules, windows, callback):
    import torch

    def hook(name):
        def collect(module, inputs):
            callback(name, inputs[0])
        return collect

    with torch.inference_mode(), ExitStack() as handles:
        for name, module in modules.items():
            handles.callback(module.register_forward_pre_hook(hook(name)).remove)
        for tokens in windows:
            ids = torch.as_tensor(tokens[:-1], dtype=torch.long, device=model.device)[None]
            decoder(model)(input_ids=ids, use_cache=False, return_dict=True)


def collect_bank(model, modules, windows, width):
    sums, counts = {}, {}

    def collect(name, x):
        value = covariance_blocks(x, width).cpu().numpy()
        sums[name] = sums[name] + value if name in sums else value
        counts[name] = counts.get(name, 0) + x.numel() // x.shape[-1]

    collect_inputs(model, modules, windows, collect)
    if set(sums) != set(modules):
        raise ValueError(f"text inference did not reach {set(modules) - set(sums)}")
    return {name: sums[name] / counts[name] for name in modules}, counts


def probe(model, modules, bank, windows, args):
    import torch

    parameters = {}
    for name, module in modules.items():
        indices = np.linspace(0, module.out_features - 1, min(args.rows, module.out_features), dtype=int)
        x = module.weight.detach()[indices].float().cpu().numpy()
        h = bank[name]
        diagonal = np.diagonal(h, axis1=1, axis2=2).ravel()[:x.shape[1]]
        candidates = {"mse": quantize(x, method=args.method), "diagonal": quantize(x, importance=diagonal, method=args.method)}
        for width in args.widths:
            sub = restrict_blocks(h, width, x.shape[1])
            for order, sweeps in ((False, 0), (True, args.sweeps)):
                label = f"hessian-{width}-{'ordered-refined' if order else 'sequential'}"
                candidates[label] = quantize_hessian(x, sub, block_width=width, damp=args.damp, activation_order=order,
                                                       sweeps=sweeps, method=args.method, device=args.search_device)
        if args.bank and args.export_width in args.widths:
            refit = args.bank / "refits" / name
            refit.mkdir(parents=True, exist_ok=True)
            (refit / "hessian.mxw").write_bytes(candidates[f"hessian-{args.export_width}-ordered-refined"].to_bytes())
            write_json(refit / "results.json", {"settings": {"projection": name, "hessian_width": args.export_width},
                                               "rows": indices.tolist()})
        parameters[name] = {"source": torch.as_tensor(x, device=model.device),
                            "variants": {k: torch.as_tensor(dequantize(v, dtype=np.float32), device=model.device)
                                         for k, v in candidates.items()}, "signal": 0., "tokens": 0,
                            "sse": dict.fromkeys(candidates, 0.)}

    def score(name, values):
        record = parameters[name]
        x = values.reshape(-1, values.shape[-1]).float()
        target = x @ record["source"].T
        record["signal"] += target.square().sum().item()
        record["tokens"] += len(x)
        for key, weight in record["variants"].items():
            record["sse"][key] += (x @ weight.T - target).square().sum().item()

    collect_inputs(model, modules, windows, score)
    return {name: {"tokens": r["tokens"], "rows": len(r["source"]), "output_nmse":
                   {key: value / r["signal"] for key, value in r["sse"].items()}} for name, r in parameters.items()}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--search-device", default="cpu")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--projection", action="append", default=[])
    parser.add_argument("--all-text", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--collect-width", type=int, choices=BLOCK_WIDTHS, default=640)
    parser.add_argument("--widths", type=int, choices=BLOCK_WIDTHS, nargs="+", default=list(BLOCK_WIDTHS))
    parser.add_argument("--method", choices=("exact", "fast"), default="fast")
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--damp", type=float, default=.01)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--export-width", type=int, choices=BLOCK_WIDTHS, default=160)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.eval_count, args.length, args.rows) < 1 or args.sweeps < 0 or args.damp <= 0:
        parser.error("invalid Hessian probe configuration")
    if not (args.bank or args.evaluation):
        parser.error("specify a Hessian bank or held-out probe")
    start = perf_counter()
    model = load_model(locate(args.model, args.revision), args.device)
    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(model.device)
    if args.all_text:
        names = [name for name, module in model.named_modules()
                 if name.startswith("model.language_model.layers.") and isinstance(module, torch.nn.Linear)]
    else:
        names = args.projection or [DEFAULT_PROJECTION]
    modules = {name: model.get_submodule(name) for name in names}
    if any(not isinstance(module, torch.nn.Linear) for module in modules.values()):
        parser.error("Hessian collection requires executed linear projections")
    windows = cached_windows(args.calibration, "calibration", args.revision, args.length, args.count)
    bank, counts = collect_bank(model, modules, windows, args.collect_width)
    if args.bank:
        args.bank.mkdir(parents=True, exist_ok=True)
        for name, tensor in bank.items():
            np.save(args.bank / (name + ".weight.npy"), tensor)
        write_json(args.bank / "manifest.json", {"revision": args.revision, "width": args.collect_width, "counts": counts})
    results = {}
    if args.evaluation:
        eval_windows = cached_windows(args.evaluation, "wikitext2", args.revision, args.length, args.eval_count)
        results = probe(model, modules, bank, eval_windows, args)
    write_json(args.output, {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                             "counts": counts, "projections": results, "seconds": perf_counter() - start,
                             "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(model.device) if gpu else None})
    print(results, flush=True)


if __name__ == "__main__":
    main()
