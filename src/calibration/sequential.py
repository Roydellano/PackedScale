"""Replay each decoder prefix before calibrating the next layer."""

import math

from src.formats.codec import HIERARCHICAL, dequantize, quantize
from .diagonal import decoder, diagonal_statistics


def sequential_diagonal(model, windows, *, codec="mxt-h2", scale="e4m4", ratio=2., method="fast",
                        search_device="cpu"):
    """Quantize one layer at a time in the working model, then collect the next diagonal."""
    import torch

    if codec not in HIERARCHICAL:
        raise ValueError("sequential replay supports the hierarchical codecs")
    layers = decoder(model).layers
    prefixes = {id(module): name for name, module in model.named_modules()}
    stats = {}
    with torch.inference_mode():
        for i, layer in enumerate(layers):
            prefix = prefixes[id(layer)]
            following = layers[i + 1] if i + 1 < len(layers) else None
            local, _ = diagonal_statistics(model, windows, prefix=prefix, stop_at=following, output_head=False)
            stats.update(local)
            for key, parameter in layer.named_parameters():
                if parameter.ndim < 2 or not parameter.is_floating_point():
                    continue
                width = math.prod(parameter.shape[1:])
                rows = parameter.reshape(len(parameter), width)
                diagonal = local.get(f"{prefix}.{key}")
                step = max(1, 1_048_576 // width // 8 * 8)
                for start in range(0, len(rows), step):
                    part = rows[start:start + step]
                    x = part.float().cpu().numpy()
                    encoded = quantize(x, codec, scale=scale, ratio=ratio, importance=diagonal,
                                       method=method, device=search_device)
                    part.copy_(torch.from_numpy(dequantize(encoded, dtype=x.dtype)))
            print(f"Replayed and calibrated decoder layer {i + 1}/{len(layers)}", flush=True)
    head, count = diagonal_statistics(model, windows, prefix="", output_head=True)
    stats.update(head)
    return stats, count
