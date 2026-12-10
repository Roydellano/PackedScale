"""Distill selected last-layer Qwen projection rows against BF16 vocabulary logits."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.calibration.diagonal import decoder
from src.formats.codec import Encoded, dequantize, quantize
from src.training.projection import distillation_loss
from .checkpoint import load_model
from .data import cached_windows
from .evaluate import diagnostics, perplexity
from .source import MODEL_ID, REVISION, locate


def capture(model, windows, projection=None):
    import torch

    base = decoder(model)
    hidden, activations, labels = [], [], []

    def save_projection(_, args):
        activations.append(args[0][0].cpu())

    def save_norm(_, args):
        hidden.append(args[0][0].cpu())

    hooks = []
    if projection is not None:
        hooks.append(model.get_submodule(projection).register_forward_pre_hook(save_projection))
        hooks.append(base.norm.register_forward_pre_hook(save_norm))
    try:
        with torch.inference_mode():
            for row in windows:
                ids = torch.as_tensor(row, device=model.device, dtype=torch.long)
                output = base(input_ids=ids[None, :-1], use_cache=False, return_dict=True)
                if projection is None:
                    hidden.append(output.last_hidden_state[0].cpu())
                labels.append(ids[1:].cpu())
    finally:
        for hook in hooks:
            hook.remove()
    if projection and sum(map(len, activations)) != sum(map(len, hidden)):
        raise ValueError("failed to align the last-layer projection and normalization inputs")
    return torch.cat(hidden), torch.cat(activations) if activations else None, torch.cat(labels)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--refresh", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=2.)
    parser.add_argument("--loss", type=float, nargs=3, default=(.2, 1., .1))
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if (min(args.count, args.eval_count, args.length, args.rows, args.steps, args.batch, args.refresh) < 1
            or args.lr <= 0 or args.temperature <= 0 or any(coef < 0 for coef in args.loss)):
        parser.error("invalid distillation configuration")
    start = perf_counter()
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats(args.device)
    training = cached_windows(args.calibration, "calibration", args.revision, args.length, args.count)
    evaluation = cached_windows(args.evaluation, "wikitext2", args.revision, args.length, args.eval_count)
    teacher = load_model(locate(args.model, args.revision), args.device)
    if teacher.config.model_type != "qwen3_5":
        raise ValueError("residual update is verified only for Qwen3.5")
    teacher_hidden, _, labels = capture(teacher, training)
    teacher_head = teacher.get_output_embeddings().weight.detach().cpu()
    _, teacher_trace = diagnostics(teacher, evaluation, 4)
    del teacher
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    model = load_model(args.archive, args.device, archive=True).requires_grad_(False)
    prefix = next(name for name, item in model.named_modules() if item is decoder(model))
    projection = f"{prefix}.layers.{len(decoder(model).layers) - 1}.mlp.down_proj"
    old_hidden, activation, student_labels = capture(model, training, projection)
    if not torch.equal(labels, student_labels):
        raise ValueError("distillation token alignment failed")
    before = perplexity(model, evaluation)
    before_agreement, _ = diagnostics(model, evaluation, 4, teacher_trace)
    module = model.get_submodule(projection)
    indices = np.linspace(0, module.out_features - 1, min(module.out_features, args.rows), dtype=int)
    ids = torch.as_tensor(indices, device=model.device)
    initial = module.weight[ids].detach().float()
    latent = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([latent], lr=args.lr, weight_decay=0.)
    teacher_head = teacher_head.to(model.device)
    importance = activation.float().square().mean(0).numpy()
    rng = np.random.default_rng(args.seed)
    losses = []
    quantized = None
    for step in range(args.steps):
        batch = rng.integers(len(activation), size=args.batch)
        if step % args.refresh == 0:
            encoded = quantize(latent.detach().cpu().numpy(), method="fast", importance=importance)
            quantized = torch.from_numpy(dequantize(encoded, dtype=np.float32)).to(model.device)
        effective = latent + (quantized - latent).detach()
        residual_change = activation[batch].to(effective) @ (effective - initial).T
        residual = old_hidden[batch].to(effective).index_add(-1, ids, residual_change)
        replay = decoder(model).norm(residual.to(module.weight.dtype))
        student_logits = model.get_output_embeddings()(replay).float()
        reference_hidden = teacher_hidden[batch].to(model.device)
        reference_logits = (reference_hidden @ teacher_head.T).float()
        loss = distillation_loss(student_logits, reference_logits, labels[batch].to(model.device), replay.float(),
                                 reference_hidden.float(), args.temperature, args.loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in {0, args.steps - 1}:
            losses.append(float(loss.detach()))
    packet = quantize(latent.detach().cpu().numpy(), method="fast", importance=importance)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "distill.mxw"
    path.write_bytes(packet.to_bytes())
    with torch.no_grad():
        decoded = dequantize(Encoded.from_bytes(path.read_bytes()), dtype=np.float32)
        module.weight.index_copy_(0, ids, torch.from_numpy(decoded).to(module.weight))
    after = perplexity(model, evaluation)
    agreement, _ = diagnostics(model, evaluation, 4, teacher_trace)
    elapsed = perf_counter() - start
    result = {"settings": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "projection": projection},
              "rows": indices.tolist(), "before_ppl": before, "after_ppl": after, "before_diagnostics": before_agreement,
              "after_diagnostics": agreement, "training_tokens": args.steps * args.batch, "cache_tokens": len(activation),
              "cache_bytes": sum(t.numel() * t.element_size() for t in (old_hidden, activation, teacher_hidden, labels)),
              "loss_endpoints": losses, "optimizer": "AdamW", "seconds": elapsed, "gpu_hours": elapsed / 3600 if gpu else 0.,
              "projection_bpw": path.stat().st_size * 8 / (len(indices) * module.in_features),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(model.device) if gpu else None}
    write_json(args.output / "results.json", result)
    print(f"distillation PPL {before['perplexity']:.5g} to {after['perplexity']:.5g}", flush=True)


if __name__ == "__main__":
    main()
