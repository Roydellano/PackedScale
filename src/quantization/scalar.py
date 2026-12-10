"""Common diagonal least-squares search over arbitrary sorted scalar alphabets."""

import numpy as np


def solve(values, weights, levels, table, *, device="cpu", method="fast"):
    """Return scale codes and digits. With table=None return continuous FP32 scales."""
    if method not in ("fast", "exact"):
        raise ValueError("scalar method must be fast or exact")
    if str(device).startswith("cuda"):
        import torch

        def run(x, w, grid):
            dtype = torch.float64 if method == "exact" else torch.float32
            args = [torch.as_tensor(a, device=device, dtype=dtype) for a in (x, w, levels)]
            scale_grid = None if grid is None else torch.as_tensor(grid, device=device, dtype=dtype)
            return tuple(a.cpu().numpy() for a in _search(*args, scale_grid, torch, method))
    else:
        def run(x, w, grid):
            return _search(x.astype(np.float64), w.astype(np.float64), levels.astype(np.float64),
                           grid, np, method)
    scales, digits = [], []
    # Bound temporary score tensors, including for large output-channel groups.
    candidates = len(table) if method == "exact" and table is not None else 14
    step = max(1, 2_500_000 // (values.shape[-1] * candidates))
    for start in range(0, len(values), step):
        part, assignments = run(values[start:start + step], weights[start:start + step], table)
        scales.append(part)
        digits.append(assignments.astype(np.uint8))
    return np.concatenate(scales), np.concatenate(digits)


def _search(x, w, levels, grid, xp, method):
    edges = (levels[1:] + levels[:-1]) * .5
    row = xp.arange(len(x)) if xp is np else xp.arange(len(x), device=x.device)

    def assign(scales):
        safe = xp.where(scales > 0, scales, 1.)
        points = x[:, None, :] / safe[:, :, None]
        # For positive scales, nearest assignment does not depend on the importance.
        return xp.searchsorted(edges, points) if xp is np else xp.bucketize(points, edges)

    def score(scales, digits):
        reconstructed = levels[digits] * scales[:, :, None]
        return ((reconstructed - x[:, None, :]) ** 2 * w[:, None, :]).sum(-1)

    if method == "exact" and grid is not None:
        proposals = xp.broadcast_to(grid, (len(x), len(grid)))
        digits = assign(proposals)
        index = score(proposals, digits).argmin(-1)
        return index, digits[row, index]

    weighted_energy = (w * x ** 2).sum(-1)
    norm = xp.sqrt(weighted_energy / xp.where(w.sum(-1) > 0, w.sum(-1), 1.))
    peak = np.abs(x).max(-1) if xp is np else x.abs().amax(-1)
    peak = peak / xp.maximum(xp.abs(levels[0]), xp.abs(levels[-1]))
    seeds = xp.stack((norm * .34, norm * .63, norm, peak), -1)
    proposals = seeds
    # Conditional least-squares steps may move to a different local assignment basin.
    for _ in range(3):
        q = levels[assign(proposals)]
        denom = (q ** 2 * w[:, None, :]).sum(-1)
        proposals = (q * (w * x)[:, None, :]).sum(-1) / xp.where(denom > 0, denom, 1.)
        proposals = xp.maximum(proposals, xp.zeros_like(proposals))
    if grid is None:
        proposals = xp.concatenate((proposals, seeds), axis=1)
        if xp is not np:
            proposals = proposals.float()
        else:
            proposals = proposals.astype(np.float32).astype(np.float64)
        digits = assign(proposals)
        index = score(proposals, digits).argmin(-1)
        return proposals[row, index], digits[row, index]
    centers = xp.searchsorted(grid, proposals)
    if xp is np:
        codes = (centers[..., None] + np.arange(-2, 2)).clip(0, len(grid) - 1)
        codes = np.column_stack((codes.reshape(len(x), -1), np.zeros(len(x), dtype=np.int64)))
    else:
        codes = (centers[..., None] + xp.arange(-2, 2, device=x.device)).clamp(0, len(grid) - 1)
        codes = xp.cat((codes.reshape(len(x), -1), xp.zeros_like(centers[:, :1])), dim=1)
    amplitudes = grid[codes]
    digits = assign(amplitudes)
    index = score(amplitudes, digits).argmin(-1)
    return codes[row, index], digits[row, index]


def exact_float(values, weights, levels):
    """Continuous single-block oracle from all positive assignment boundaries."""
    x, w, q = (np.asarray(a, dtype=np.float64) for a in (values, weights, levels))
    edges = (q[:-1] + q[1:]) * .5
    positive_edges = edges[edges != 0]
    events = (x[:, None] / positive_edges).ravel()
    bounds = np.r_[0., np.unique(events[events > 0])]
    upper = np.r_[bounds[1:], np.inf]
    sample = bounds + np.where(np.isfinite(upper), (upper - bounds) / 2, bounds + 1)
    digits = np.searchsorted(edges, x / sample[:, None])
    assignments = q[digits]
    a = np.sum(w * assignments ** 2, axis=1)
    b = np.sum(w * assignments * x, axis=1)
    scales = np.divide(b, a, out=np.zeros_like(b), where=a > 0).clip(bounds, upper).astype(np.float32)
    error = ((scales[:, None] * assignments - x) ** 2 * w).sum(-1)
    best = error.argmin()
    scale = scales[best]
    return scale, np.searchsorted(edges, x / scale) if scale else digits[best]


def fit_levels(values, weights, initial, *, style, width, iterations=8, grid=None):
    """Alternate conditional scale and centroid updates on fitting rows only."""
    magnitude = np.max(np.abs(initial))
    levels = np.asarray(initial, dtype=np.float64) / magnitude
    values = np.asarray(values, dtype=np.float64)
    weights = np.broadcast_to(weights, values.shape)
    padding = -values.shape[-1] % width
    x = np.pad(values, ((0, 0), (0, padding))).reshape(-1, width)
    w = np.pad(weights, ((0, 0), (0, padding))).reshape(-1, width)
    center = len(levels) // 2
    zero = np.abs(levels).argmin()
    for _ in range(iterations):
        active = levels if grid is None else levels.astype(np.float16).astype(np.float64)
        scales, digits = solve(x, w, active, grid)
        if grid is not None:
            scales = grid[scales]
        regression = np.bincount(digits.ravel(), (w * scales[:, None] * x).ravel(), minlength=len(levels))
        energy = np.bincount(digits.ravel(), (w * scales[:, None] ** 2).ravel(), minlength=len(levels))
        if style == "symmetric":
            signed = regression[-center:] - regression[:center][::-1]
            mass = energy[-center:] + energy[:center][::-1]
            positive = np.divide(signed, mass, out=levels[-center:].copy(), where=mass > 0)
            positive = np.sort(positive.clip(1e-4))
            levels = np.r_[-positive[::-1], [0.] if len(levels) % 2 else [], positive]
        else:
            levels = np.divide(regression, energy, out=levels.copy(), where=energy > 0)
            if style == "zero":
                levels[zero] = 0.
            levels.sort()
            zero = np.abs(levels).argmin()
        levels /= np.max(np.abs(levels))
    return levels


def lloyd_max(values, weights, initial, *, width, iterations=24):
    """Cluster RMS-normalized scalars with a fixed block normalization during fitting."""
    x = np.asarray(values, dtype=np.float64)
    w = np.broadcast_to(weights, x.shape)
    padding = -x.shape[-1] % width
    x = np.pad(x, ((0, 0), (0, padding))).reshape(-1, width)
    w = np.pad(w, ((0, 0), (0, padding))).reshape(-1, width)
    rms = np.sqrt((w * x ** 2).sum(1) / np.maximum(w.sum(1), np.finfo(float).tiny))
    data = (x / np.where(rms > 0, rms, 1.)[:, None]).ravel()
    weighted_pixels = w.ravel()
    levels = np.asarray(initial, dtype=float)
    for _ in range(iterations):
        digits = np.searchsorted((levels[:-1] + levels[1:]) / 2, data)
        mass = np.bincount(digits, weighted_pixels, minlength=len(levels))
        sums = np.bincount(digits, data * weighted_pixels, minlength=len(levels))
        levels = np.divide(sums, mass, out=levels.copy(), where=mass > 0)
    return levels / np.max(np.abs(levels))
