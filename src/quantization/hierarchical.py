"""Exhaustive and shortlisted searches over serialized scales."""

import numpy as np


def _numpy_scores(x, weights, scales, ratio):
    def group_gain(amplitudes):
        a = amplitudes[:, :, None, None]
        gain = np.maximum(0, a * (2 * x[:, None] - a))
        return (gain * weights[:, None]).sum(axis=-1)

    low = group_gain(scales)
    high = group_gain(scales * ratio)
    return np.maximum(low, high).sum(axis=-1)


def _torch_scores(x, weights, scales, ratio, device):
    import torch

    x = torch.as_tensor(x, device=device)
    weights = torch.as_tensor(weights, device=device)
    scales = torch.as_tensor(scales, device=device)

    def group_gain(amplitudes):
        a = amplitudes[:, :, None, None]
        return ((a * (2 * x[:, None] - a)).clamp_min(0) * weights[:, None]).sum(dim=-1)

    return torch.maximum(group_gain(scales), group_gain(scales * ratio)).sum(dim=-1).cpu().numpy()


def solve_blocks(blocks, weights, table, group, ratio, *, method="exact", device="cpu"):
    """Return base codes, modifier bits and ternary values for each block.

    Compare improvements over an all-zero reconstruction. Normalize each block
    for stable FP64 scoring, including finite values near the FP32 limits.
    """
    if method not in {"exact", "fast"}:
        raise ValueError("method must be exact or fast")
    count, width = blocks.shape
    codes = np.empty(count, dtype=np.uint8)
    modifiers = np.empty((count, width // group), dtype=np.uint8)
    ternary = np.empty((count, width), dtype=np.int8)
    step = 384 if method == "exact" else 4096
    for start in range(0, count, step):
        part = slice(start, start + step)
        x = np.abs(blocks[part].astype(np.float64))
        w = weights[part].astype(np.float64)
        norm = np.max(np.where(w > 0, x, 0), axis=1, keepdims=True)
        norm = np.where(norm > 0, norm, 1)
        x = (np.where(w > 0, x, 0) / norm).reshape(-1, width // group, group)
        w /= np.where(w.max(axis=1, keepdims=True) > 0, w.max(axis=1, keepdims=True), 1)
        w = w.reshape(x.shape)
        if method == "exact":
            candidates = np.broadcast_to(np.arange(len(table)), (len(x), len(table)))
        else:
            probes = norm * np.array([.16, .25, .35, .5, .67, .85, 1, 1.4])
            if ratio > 1:
                probes = np.concatenate((probes, norm / ratio * np.array([.35, .65, 1.])), axis=1)
            idx = np.searchsorted(table, probes)
            candidates = np.sort(np.column_stack((np.zeros(len(x), dtype=int), idx, idx - 1)), axis=1)
            candidates = candidates.clip(0, len(table) - 1)
        scales = np.minimum(table[candidates] / norm, 2)
        if device == "cpu":
            gains = _numpy_scores(x, w, scales, ratio)
        else:
            gains = _torch_scores(x, w, scales, ratio, device)
        best = candidates[np.arange(len(x)), gains.argmax(axis=1)]
        base = np.minimum(table[best] / norm[:, 0], 2)[:, None, None]
        low = (np.maximum(0, base * (2 * x - base)) * w).sum(axis=2)
        high_amp = base * ratio
        high = (np.maximum(0, high_amp * (2 * x - high_amp)) * w).sum(axis=2)
        bits = high > low
        active = (2 * x > np.where(bits[..., None], high_amp, base)) & (w > 0)
        codes[part] = best
        modifiers[part] = bits
        ternary[part] = np.where(active.reshape(-1, width), np.sign(blocks[part]), 0)
    return codes, modifiers, ternary
