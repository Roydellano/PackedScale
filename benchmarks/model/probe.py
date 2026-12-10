"""Probe diagonal weighting and boundary error compensation on real layer inputs."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.metrics import write_json
from src.calibration.diagonal import decoder
from src.formats.codec import dequantize, quantize
from .checkpoint import load_model
from .data import CALIBRATION, EVALUATION, text_windows
from .source import MODEL_ID, REVISION, locate


def compensate(weights, reconstruction, diagonal, cross):
    """Approximate adjacent-block coupling using the preceding block's residual."""
    adjusted = weights.copy()
    edges = np.arange(40, weights.shape[1], 40)
    damping = max(float(diagonal.mean()) * .001, 1e-12)
    coefficient = cross[edges - 1] / (diagonal[edges] + damping)
    adjusted[:, edges] += (weights[:, edges - 1] - reconstruction[:, edges - 1]) * coefficient
    return adjusted


def probe(model, tokenizer, args):
    import torch

    module = model.get_submodule(args.projection)
    if not isinstance(module, torch.nn.Linear):
        raise TypeError("the probe requires an executed linear projection")
    ids = np.linspace(0, module.out_features - 1, min(args.rows, module.out_features), dtype=int)
    weight = module.weight.detach()[ids].float().cpu().numpy()
    target = torch.as_tensor(weight, device=model.device)
    diag = torch.zeros(module.in_features, device=model.device)
    cross = torch.zeros(module.in_features - 1, device=model.device)
    total = 0

    def collect(_, inputs):
        nonlocal total
        x = inputs[0].reshape(-1, module.in_features).float()
        diag.add_(x.square().sum(dim=0))
        cross.add_((x[:, :-1] * x[:, 1:]).sum(dim=0))
        total += len(x)

    def run(ids):
        tokens = torch.as_tensor(ids[:-1], device=model.device, dtype=torch.long)[None]
        decoder(model)(input_ids=tokens, use_cache=False, return_dict=True)

    with torch.inference_mode():
        handle = module.register_forward_pre_hook(collect)
        try:
            for ids in text_windows(tokenizer, CALIBRATION, args.length, limit=args.windows, seed=args.seed):
                run(ids)
        finally:
            handle.remove()
        if not total:
            raise ValueError("calibration did not reach the selected projection")
        diagonal = (diag / total).cpu().numpy()
        adjacent = (cross / total).cpu().numpy()
        def encode(values, importance=None):
            return dequantize(quantize(values, importance=importance), dtype=np.float32)

        weighted = encode(weight, diagonal)
        candidates = {"mse": encode(weight), "diagonal": weighted,
                      "compensation": encode(compensate(weight, weighted, diagonal, adjacent), diagonal)}
        packed = {key: torch.as_tensor(value, device=model.device) for key, value in candidates.items()}
        errors = dict.fromkeys(candidates, 0.0)
        signal = 0.
        evaluated = 0

        def compare(_, inputs):
            nonlocal signal, evaluated
            x = inputs[0].reshape(-1, module.in_features).float()
            original = x @ target.T
            signal += original.square().sum().item()
            evaluated += len(x)
            for key, candidate in packed.items():
                error = x @ candidate.T - original
                errors[key] += error.square().sum().item()

        handle = module.register_forward_pre_hook(compare)
        try:
            for ids in text_windows(tokenizer, EVALUATION["wikitext2"], args.length, limit=args.windows):
                run(ids)
        finally:
            handle.remove()
    if not signal:
        raise ValueError("evaluation did not produce nonzero reference outputs")
    return {"rows": len(weight), "calibration_tokens": total, "held_out_tokens": evaluated,
            "output_nmse": {key: error / signal for key, error in errors.items()}}


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--projection", default="model.language_model.layers.3.self_attn.o_proj")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path("results/model/compensation-probe.json"))
    args = parser.parse_args()
    if min(args.rows, args.windows, args.length) < 1:
        parser.error("sample sizes must be positive")
    snapshot = locate(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = load_model(snapshot, args.device)
    result = probe(model, tokenizer, args)
    write_json(args.output, {"settings": {**vars(args), "output": str(args.output)}, **result})
    print(result, flush=True)


if __name__ == "__main__":
    main()
