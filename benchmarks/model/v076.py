"""Globally aligned latent-weight and hard-code adaptation of a decoder projection."""

import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize
from src.formats.scalar import encode, fields
from .checkpoint import load_model, storage_report
from .evaluate import decoder, diagnostics, perplexity
from .overlay import overlay
from .source import REVISION, Snapshot, layer_index
from .v071 import CALIBRATION
from .v075 import mxt
from .vector_books import load_diagonal


def release():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def train_rows(path, tokens):
    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache["settings"]["revision"] != REVISION:
        raise ValueError("training data revision differs from the checkpoint")
    chosen, total = [], 0
    for row in cache["windows"][:-8]:
        sample = row[:min(tokens-total, len(row)-1)+1]
        chosen.append(sample)
        total += len(sample)-1
        if total == tokens:
            break
    if total != tokens or len({tuple(x) for x in chosen}) != len(chosen):
        raise ValueError("training token request exceeds the unique available window positions")
    return chosen, cache["windows"][-8:]


def teacher_cache(snapshot, windows, cohorts, top, temperature):
    import torch

    teacher = load_model(snapshot, "cuda")
    result = []
    with torch.inference_mode():
        for row in windows:
            ids = torch.tensor(row[:-1], device="cuda")[None]
            hidden = decoder(teacher)(input_ids=ids, use_cache=False).last_hidden_state[0]
            saved = []
            for states in hidden.split(64):
                logits = teacher.get_output_embeddings()(states).float() / temperature
                values, indices = logits.topk(top, dim=-1)
                logp = values - logits.logsumexp(dim=-1, keepdim=True)
                saved.append((indices.cpu(), logp.to(torch.float16).cpu()))
            result.append(saved)
    references = {name: diagnostics(teacher, rows, 8)[1] for name, rows in cohorts.items()}
    del teacher
    release()
    return result, references


def package(base, entry):
    with (base / "weights.bin").open("rb") as stream:
        stream.seek(entry["offset"])
        packets = [Encoded.from_bytes(stream.read(n)) for n in entry["parts"]]
    if "scalar_table" in entry:
        ref = entry["scalar_table"]
        raw = (base / "scalar-codebooks.bin").read_bytes()
        alphabet = raw[ref["offset"]:ref["offset"]+ref["bytes"]]
        packets = [replace(packet, alphabet=alphabet) for packet in packets]
    return packets


def decode(packets, device):
    import torch

    return torch.from_numpy(np.concatenate([dequantize(p, dtype=np.float32) for p in packets])).to(
        device=device, dtype=torch.bfloat16)


def refit(latent, original, weights):
    data = latent.detach().float().cpu().numpy()
    cursor = 0
    packets = []
    for old in original:
        layout, books, book_group, *_ = fields(old)
        width = old.shape[0]
        packet = encode(data[cursor:cursor+width], layout, books, importance=weights,
                        normalization=old.global_scale, learned=old.learned or None, book_group=book_group,
                        kind=old.scalar["book_dtype"], device="cuda")
        if packet.alphabet != old.alphabet or len(packet.payload) != len(old.payload):
            raise ValueError("latent export changed the representation or storage budget")
        packets.append(packet)
        cursor += width
    return packets


def student_loss(logits, labels, teacher, temperature):
    import torch
    import torch.nn.functional as F

    indices, log_ref = [x.to(logits.device) for x in teacher]
    scaled = logits / temperature
    candidate = scaled.gather(1, indices) - scaled.logsumexp(dim=1, keepdim=True)
    reference = log_ref.float().exp()
    ref_other = (1 - reference.sum(1)).clamp_min(1e-6)
    candidate_other = (1 - candidate.exp().sum(1)).clamp_min(1e-6)
    kl = (reference * (log_ref.float() - candidate)).sum(1) + ref_other * (ref_other.log() - candidate_other.log())
    return F.cross_entropy(logits, labels), kl.mean() * temperature**2


def paired_nll(parent, adapted, draws=2000, seed=1729):
    before = np.asarray(parent["window_losses"])
    after = np.asarray(adapted["window_losses"])
    if before.shape != after.shape or not np.array_equal(before[:, 1], after[:, 1]):
        raise ValueError("adaptation results must use matched validation targets")
    chosen = np.random.default_rng(seed).integers(len(before), size=(draws, len(before)))
    delta = (after[chosen, 0] - before[chosen, 0]).sum(1)/before[chosen, 1].sum(1)
    return {"nll_change": adapted["mean_nll"] - parent["mean_nll"],
            "paired_ci95": np.quantile(delta, [.025, .975]).tolist()}


def run(args):
    import torch
    import torch.nn.functional as F

    if (args.tokens < 1 or args.reassign < 1 or args.temperature <= 0 or not 0 <= args.kl_weight <= 1
            or args.top < 1 or args.validation_windows < 1):
        raise ValueError("invalid training configuration")
    train, held = train_rows(args.train, args.tokens)
    held = [row[:257] for row in held[:args.validation_windows]]
    extra = []
    if args.dev_c4:
        cache = json.loads(args.dev_c4.read_text(encoding="utf-8"))
        if cache["settings"]["revision"] != REVISION or cache["settings"]["corpus"] != "c4":
            raise ValueError("expected an independent C4 development cache for the pinned source")
        extra = cache["windows"][:args.validation_windows]
    cohorts = {"fineweb-held-out": held}
    if extra:
        cohorts["c4-held-out"] = [row[:257] for row in extra]
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    teacher, references = teacher_cache(args.source, train, cohorts, args.top, args.temperature)
    teacher_time = perf_counter()-started
    manifest = json.loads((args.base / "manifest.json").read_text(encoding="utf-8"))
    candidates = [e for e in manifest["tensors"] if layer_index(e["name"]) == args.layer
                  and e["name"].endswith(".mlp.down_proj.weight") and ".language_model." in e["name"]]
    if len(candidates) != 1:
        raise ValueError("expected one language-model MLP down projection")
    entry = candidates[0]
    original = package(args.base, entry)
    importance = load_diagonal(CALIBRATION).get(entry["name"])
    with Snapshot(args.source) as source:
        original_weight = source.tensors[entry["name"]][:].float().numpy()

    def signed_error(packets):
        delta = np.concatenate([dequantize(p, dtype=np.float32) for p in packets]) - original_weight
        rms = max(float(np.mean(original_weight**2)**.5), 1e-12)
        return {"normalized_signed_error": float(delta.mean()/rms),
                "normalized_rms_channel_error": float(np.mean(delta.mean(1)**2)**.5/rms)}

    student = load_model(args.base, "cuda", archive=True)
    student.requires_grad_(False)
    pre = {key: perplexity(student, rows, bootstrap=600) for key, rows in cohorts.items()}
    before = {name: diagnostics(student, rows, 8, references[name])[0] for name, rows in cohorts.items()}
    projection = student.get_submodule(entry["name"].removesuffix(".weight"))
    latent = torch.nn.Parameter(projection.weight.detach().float())
    hard = projection.weight.detach()
    original_forward = projection.forward

    def forward(values):
        # Exact hard coefficients in the forward pass and an identity weight gradient.
        weights = hard.float() + (latent - latent.detach())
        return F.linear(values, weights.to(values.dtype), projection.bias)

    projection.forward = forward
    optim = torch.optim.AdamW([latent], lr=args.lr, weight_decay=0.)
    history = []
    for step, (row, cached) in enumerate(zip(train, teacher, strict=True), 1):
        ids = torch.tensor(row, device="cuda")
        optim.zero_grad(set_to_none=True)
        hidden = decoder(student)(input_ids=ids[None, :-1], use_cache=False).last_hidden_state[0]
        gradient = torch.empty_like(hidden)
        ce_sum = kl_sum = 0.
        for start, target in enumerate(cached):
            lo = start * 64
            hi = lo + len(target[0])
            activations = hidden[lo:hi].detach().requires_grad_(True)
            logits = student.get_output_embeddings()(activations).float()
            ce, kl = student_loss(logits, ids[lo+1:hi+1], target, args.temperature)
            (((1-args.kl_weight)*ce + args.kl_weight*kl) * (hi-lo)/len(hidden)).backward()
            gradient[lo:hi] = activations.grad
            ce_sum += float(ce.detach()) * (hi-lo)
            kl_sum += float(kl.detach()) * (hi-lo)
        hidden.backward(gradient)
        optim.step()
        if step % args.reassign == 0 or step == len(train):
            packets = refit(latent, original, importance)
            hard = decode(packets, "cuda")
        history.append({"step": step, "targets": len(hidden),
                        "ce": ce_sum/len(hidden), "teacher_coarse_kl": kl_sum/len(hidden)})
        if step % 20 == 0:
            print(f"QAT {step}/{len(train)} unique windows", flush=True)
            write_json(args.output, {"status": "training", "revision": REVISION, "tensor": entry["name"],
                                     "targets_processed": sum(row["targets"] for row in history),
                                     "cuda_wall_hours": (perf_counter()-started)/3600., "history": history,
                                     "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
    projection.forward = original_forward
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    del student, projection, original_forward, forward, latent, hard, optim, hidden, gradient, logits, activations, ce, kl
    release()
    overlay(args.base, args.destination, {}, whole_tensors={entry["name"]: (packets, "global-ce-kl-reassignment")})
    exported = load_model(args.destination, "cuda", archive=True)
    post = {key: perplexity(exported, rows, bootstrap=600) for key, rows in cohorts.items()}
    after = {name: diagnostics(exported, rows, 8, references[name])[0] for name, rows in cohorts.items()}
    changes = [0, 0]
    for parent, trained in zip(original, packets, strict=True):
        original_fields, trained_fields = fields(parent), fields(trained)
        changes[0] += int(np.count_nonzero(original_fields[4] != trained_fields[4]))
        changes[1] += int(np.count_nonzero(original_fields[5] != trained_fields[5]))
    elapsed_hours = (perf_counter()-started)/3600.
    paired = {name: paired_nll(pre[name], post[name]) for name in cohorts}
    for result in paired.values():
        result["nll_reduction_per_million_training_tokens"] = -result["nll_change"]/(args.tokens/1e6)
        result["nll_reduction_per_cuda_wall_hour"] = -result["nll_change"]/elapsed_hours
    return {"status": "complete", "revision": REVISION, "unique_training_tokens": args.tokens,
            "repeated_training_positions": 0,
            "training_windows": len(train), "trainable_parameters": int(np.prod(entry["shape"])),
            "archive_quantized_parameters": manifest["quantized_parameters"], "tensor": entry["name"],
            "changed_weight_codes": changes[0], "changed_scale_codes": changes[1],
            "teacher_cache_bytes": sum(indices.numel()*indices.element_size()+p.numel()*p.element_size()
                                       for row in teacher for indices, p in row),
            "training_cohort_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
            "c4_development_sha256": hashlib.sha256(args.dev_c4.read_bytes()).hexdigest() if args.dev_c4 else None,
            "teacher_seconds": teacher_time, "cuda_wall_hours": elapsed_hours,
            "peak_allocated_bytes": max(peak, torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": max(reserved, torch.cuda.max_memory_reserved()),
            "pre": pre, "post": post, "pre_vs_bf16": before, "post_vs_bf16": after, "history": history,
            "paired_development": paired,
            "signed_weight_error": {"pre": signed_error(original), "post": signed_error(packets)},
            "base_storage": storage_report(args.base), "export_storage": storage_report(args.destination),
            "base_active_storage": mxt(args.base)["active"], "export_active_storage": mxt(args.destination)["active"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/v071-q5-6x14-g24-s6"))
    parser.add_argument("--source", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--train", type=Path, default=Path(".cache/recovery/v076-train.json"))
    parser.add_argument("--dev-c4", type=Path)
    parser.add_argument("--tokens", type=int, default=100000)
    parser.add_argument("--validation-windows", type=int, default=4)
    parser.add_argument("--layer", type=int, default=31)
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--kl-weight", type=float, default=.3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--reassign", type=int, default=16)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    result["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.output, result)


if __name__ == "__main__":
    main()
