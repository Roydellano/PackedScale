"""Continuous base-scale oracle for diagonal or unweighted ternary objectives."""

import numpy as np


def oracle_block(values, weights=None, *, group=5, ratio=2.0):
    """Enumerate the breakpoints of the per-group envelope and test its vertices.

    For fixed active trits the gain is a*s - b*s². Group modifier switches
    contribute additional breakpoints at the positive roots of gain differences.
    The returned scale is unrestricted FP32 and has no archive representation.
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    fp32_max = np.finfo(np.float32).max
    if (x.ndim != 1 or not x.size or x.size % group or w.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any()
            or (np.abs(x) > fp32_max).any() or not np.isfinite(ratio) or ratio < 1):
        raise ValueError("expected finite grouped weights, nonnegative importance, and ratio >= 1")
    if w.max():
        w = w / w.max()
    magnitudes = np.abs(x).reshape(-1, group, 1)
    importance = w.reshape(-1, group, 1)
    factors = np.array([1., ratio])
    thresholds = 2 * magnitudes / factors
    grid = np.unique(np.r_[0., thresholds.ravel()])
    candidates = list(grid)
    for left, right in zip(grid[:-1], grid[1:]):
        enabled = thresholds > (left + right) / 2
        linear = (2 * magnitudes * importance * enabled).sum(axis=1) * factors
        quadratic = (importance * enabled).sum(axis=1) * factors**2
        da = linear[:, 1] - linear[:, 0]
        db = quadratic[:, 1] - quadratic[:, 0]
        roots = np.divide(da, db, out=np.zeros_like(da), where=db != 0)
        splits = np.sort(np.r_[left, roots[(roots > left) & (roots < right)], right])
        for lo, hi in zip(splits[:-1], splits[1:]):
            mid = (lo + hi) / 2
            choice = (linear[:, 1] - mid * quadratic[:, 1] > linear[:, 0] - mid * quadratic[:, 0]).astype(int)
            a = np.take_along_axis(linear, choice[:, None], axis=1).sum()
            b = np.take_along_axis(quadratic, choice[:, None], axis=1).sum()
            candidates.extend([lo, hi, np.clip(a / (2 * b), lo, hi) if b else lo])
    finite = np.asarray(candidates).clip(0, fp32_max).astype(np.float32)
    upper = np.nextafter(finite.clip(0, np.nextafter(fp32_max, np.float32(0))), np.float32(np.inf))
    candidates = np.unique(np.concatenate((finite, np.nextafter(finite, np.float32(0)), upper))).astype(np.float64)
    amplitudes = candidates[:, None, None, None] * factors
    active = 2 * magnitudes[None] > amplitudes
    reconstructed = np.where(active, amplitudes, 0.)
    errors = (((magnitudes[None] - reconstructed) ** 2) * importance[None]).sum(axis=2)
    best = errors.min(axis=2).sum(axis=1).argmin()
    bits = errors[best].argmin(axis=-1)
    levels = candidates[best] * factors[bits]
    result = np.where(np.abs(x).reshape(-1, group) * 2 > levels[:, None], levels[:, None], 0.).ravel()
    return float(candidates[best]), result * np.sign(x)
