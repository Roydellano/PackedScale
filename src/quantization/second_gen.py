"""Serialized scale, adaptive mode and vector-codebook search for MXT V0.6."""

import math

import numpy as np

from src.formats.packing import pack_ternary
from src.formats.quinary import POWERS, QUINARY, pack_quinary, quinary_scales
from src.formats.scales import RATIOS, nearest, scale_table
from src.formats.second_gen import adaptive_tables, coefficients, vector_records, vector_table
from .hierarchical import solve_blocks


def _normalise(x, w):
    scale = np.max(np.where(w > 0, np.abs(x), 0), axis=1, keepdims=True).astype(np.float64)
    scale[scale == 0] = 1
    weights = w.astype(np.float64)
    norm = weights.max(axis=1, keepdims=True)
    weights /= np.where(norm > 0, norm, 1)
    return np.where(weights > 0, x / scale, 0.), weights, scale


def _proposals(x, w, norm, table, ratio, *, broad=False):
    mean = (np.abs(x) * w).sum(axis=1, keepdims=True) / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
    relative = [.14, .24, .36, .52, .75, 1.] if broad else [.22, .38, .62, 1.]
    probes = np.column_stack((np.broadcast_to(relative, (len(x), len(relative))), mean, mean * 1.7,
                              np.full((len(x), 1), 1 / ratio))) * norm
    upper = np.searchsorted(table, probes)
    return np.sort(np.column_stack((np.zeros(len(x), dtype=np.int32), upper - 1, upper)), axis=1).clip(0, len(table) - 1)


def _backend(x, w, device, score, *args):
    if device == "cpu":
        return score(np, x, w, *args)
    import torch

    with torch.no_grad():
        xp_args = [torch.as_tensor(value, device=device) if isinstance(value, np.ndarray) else value for value in args]
        return score(torch, torch.as_tensor(x, device=device), torch.as_tensor(w, device=device), *xp_args).cpu().numpy()


def _h2_scores(xp, x, w, amplitudes, ratio, group):
    a = amplitudes[..., None]
    low = xp.maximum(a * (2 * xp.abs(x[:, None]) - a), a * 0) * w[:, None]
    b = a * ratio
    high = xp.maximum(b * (2 * xp.abs(x[:, None]) - b), b * 0) * w[:, None]
    shape = (*amplitudes.shape, -1, group)
    return xp.maximum(low.reshape(shape).sum(-1), high.reshape(shape).sum(-1)).sum(-1)


def _h2_assign(x, w, scale, ratio, group):
    absx = np.abs(x).reshape(len(x), -1, group)
    weights = w.reshape(absx.shape)
    a = scale[:, None, None]
    high = a * ratio
    low_gain = (np.maximum(0, a * (2 * absx - a)) * weights).sum(-1)
    high_gain = (np.maximum(0, high * (2 * absx - high)) * weights).sum(-1)
    bits = high_gain > low_gain
    level = np.where(bits[..., None], high, a)
    trits = ((2 * absx > level) & (weights > 0)).reshape(x.shape) * np.sign(x)
    return bits.astype(np.uint8), trits.astype(np.int8), np.maximum(low_gain, high_gain).sum(-1)


def solve_h2(x, w, table, group, ratio, *, method="exact", device="cpu"):
    """Exhaustive diagonal reference or moment shortlist with encoded-scale refinement."""
    if method == "exact":
        return solve_blocks(x, w, table, group, ratio, method=method, device=device)
    if method != "fast":
        raise ValueError("unknown search method")
    codes = np.empty(len(x), dtype=np.uint8)
    all_bits = np.empty((len(x), x.shape[1] // group), dtype=np.uint8)
    all_trits = np.empty(x.shape, dtype=np.int8)
    for start in range(0, len(x), 4096):
        selection = slice(start, start + 4096)
        y, weights, norm = _normalise(x[selection], w[selection])
        candidates = _proposals(y, weights, norm, table, ratio)
        amplitudes = np.minimum(table[candidates] / norm, 2)
        # The shortlisted GPU path compares bounded relative values in FP32.
        # Final assignment and refinement are scored in FP64 on either device.
        if device != "cpu":
            scores = _backend(y.astype(np.float32), weights.astype(np.float32), device, _h2_scores,
                              amplitudes.astype(np.float32), ratio, group)
        else:
            scores = _backend(y, weights, device, _h2_scores, amplitudes, ratio, group)
        best = candidates[np.arange(len(y)), scores.argmax(1)]
        bits, trits, gains = _h2_assign(y, weights, (table[best] / norm[:, 0]).clip(max=2), ratio, group)
        for _ in range(2):
            direction = trits * np.where(np.repeat(bits, group, axis=1), ratio, 1.)
            denominator = (weights * direction**2).sum(1)
            optimum = (weights * y * direction).sum(1) / np.maximum(denominator, 1e-30)
            code = nearest(optimum * norm[:, 0], table)
            new_bits, new_trits, improve = _h2_assign(y, weights, (table[code] / norm[:, 0]).clip(max=2), ratio, group)
            better = (improve > gains) | ((improve == gains) & (code < best))
            best[better], bits[better], trits[better], gains[better] = (
                code[better], new_bits[better], new_trits[better], improve[better])
        codes[selection], all_bits[selection], all_trits[selection] = best, bits, trits
    return codes, all_bits, all_trits


def _ternary_level(x, weights, table):
    """Best serialized positive scale across all nested active sets."""
    order = np.argsort(-np.abs(x), axis=-1, kind="stable")
    w = np.take_along_axis(weights, order, axis=-1)
    values = np.take_along_axis(np.abs(x), order, axis=-1)
    a, b = np.cumsum(values * w, axis=-1), np.cumsum(w, axis=-1)
    optimum = np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    codes = nearest(optimum, table)
    amplitudes = table[codes]
    score = amplitudes * (2 * a - amplitudes * b)
    c = np.take_along_axis(codes, score.argmax(axis=-1)[..., None], axis=-1)[..., 0]
    c = np.where(weights.sum(axis=-1) > 0, c, 0)
    return c


def _split_scores(xp, x, w, amplitudes, ratio):
    magnitude = 2 * xp.abs(x[:, None])
    base = amplitudes[..., None]
    a = xp.maximum(base * (magnitude - base), base * 0) * w[:, None]
    high = base * ratio
    b = xp.maximum(high * (magnitude[..., 10:] - high), high * 0) * w[:, None, 10:]
    return a[..., :10].sum(-1) + xp.maximum(a[..., 10:].sum(-1), b.sum(-1))


def _split_levels(values, w, table, ratio, method, device):
    x, importance, norm = _normalise(values.reshape(-1, 20), w.reshape(-1, 20))
    if method == "exact":
        candidates = np.broadcast_to(np.arange(len(table)), (len(x), len(table)))
    else:
        candidates = _proposals(x, importance, norm, table, ratio)
    scale = (table[candidates] / norm).clip(max=2)
    scores = _backend(x, importance, device, _split_scores, scale, ratio)
    chosen = candidates[np.arange(len(x)), scores.argmax(1)].astype(np.uint16)
    base = table[chosen]
    magnitude, weight = np.abs(x[:, 10:]), importance[:, 10:]
    a = (base[:, None] / norm).clip(max=2)
    b = a * ratio
    use_high = ((np.maximum(0, b*(2*magnitude-b)) - np.maximum(0, a*(2*magnitude-a))) * weight).sum(1) > 0
    codes = (chosen | use_high.astype(np.uint16) << 6).reshape(-1, 2)
    scales = np.stack((base, base * np.where(use_high, ratio, 1.)), axis=1).reshape(-1, 4)
    return scales, codes[:, 0] | codes[:, 1] << 7


def _adaptive(x, weights, ratio, method, device, profile, tile, complexity, scale_factor):
    from src.formats.codec import _blocks

    original = x.shape[1]
    x, weights = _blocks(x, 40), _blocks(weights, 40)
    one, two, palettes, shared = [piece * scale_factor for piece in adaptive_tables(profile)]
    trailers = np.empty(len(x), dtype=np.uint16)
    ternary = np.empty(x.shape, dtype=np.int8)
    if type(tile) is not int or tile < 1 or not np.isfinite(complexity) or complexity < 0:
        raise ValueError("invalid adaptive tile or complexity weight")
    # Tiles end at output rows and every member uses the same mode. A row-ratio
    # subgroup in the outer encoder also ends at a row boundary.
    blocks_per_row = math.ceil(original / 40)
    rows_per_chunk = max(1, 4096 // blocks_per_row)
    step = rows_per_chunk * blocks_per_row
    for start in range(0, len(x), step):
        part = slice(start, start + step)
        values, w = x[part].astype(np.float64), weights[part].astype(np.float64)
        magnitude = np.abs(values)
        signal = (w * values**2).sum(1)
        modes = []
        payloads = []
        costs = []

        def save(amplitudes, payload):
            expanded = np.broadcast_to(amplitudes, values.shape)
            trits = np.where((2 * magnitude > expanded) & (w > 0), np.sign(values), 0).astype(np.int8)
            error = w * (values - trits * expanded)**2
            modes.append(trits)
            payloads.append(np.asarray(payload, dtype=np.uint16))
            costs.append(error.sum(1))

        c = _ternary_level(values, w, one)
        save(one[c, None], c)
        if profile == "split":
            scales, payload = _split_levels(values, w, shared, ratio, method, device)
            save(np.repeat(scales, 10, axis=1), payload)
        else:
            c = _ternary_level(values.reshape(-1, 2, 20), w.reshape(-1, 2, 20), two).astype(np.uint16)
            save(np.repeat(two[c], 20, axis=1), c[:, 0] | c[:, 1] << 7)
        magnitudes = magnitude.reshape(-1, 4, 10)
        importance = w.reshape(magnitudes.shape)
        best_score = np.full(len(values), -np.inf)
        best_selector = np.zeros(len(values), dtype=np.uint16)
        best_four = np.zeros((len(values), 4), dtype=np.uint16)
        for selector, palette in enumerate(palettes):
            codes = _ternary_level(magnitudes, importance, palette)
            scale = palette[codes][..., None]
            score = (importance * np.maximum(0, scale * (2 * magnitudes - scale))).sum((1, 2))
            better = score > best_score
            best_four[better], best_selector[better], best_score[better] = codes[better], selector, score[better]
        payload = best_selector | (best_four << np.array([2, 5, 8, 11], dtype=np.uint16)).sum(1).astype(np.uint16)
        save(np.repeat(palettes[best_selector[:, None], best_four], 10, axis=1), payload)
        code, bits, _ = solve_h2(values, w, shared, 5, ratio, method=method, device=device)
        payload = code.astype(np.uint16) | (bits.astype(np.uint16) << np.arange(6, 14, dtype=np.uint16)).sum(1).astype(np.uint16)
        save(np.repeat(shared[code, None] * np.where(bits, ratio, 1.), 5, axis=1), payload)
        groups = [1, 4 if profile == "split" else 2, 4, 8]
        costs = np.stack(costs, axis=1) + complexity * signal[:, None] * np.asarray(groups)
        if tile == 1:
            choice = costs.argmin(axis=1)
        else:
            shaped = costs.reshape(-1, blocks_per_row, 4)
            grouped = np.add.reduceat(shaped, np.arange(0, blocks_per_row, tile), axis=1).argmin(axis=-1)
            choice = np.repeat(grouped, tile, axis=1)[:, :blocks_per_row].ravel()
        chosen = np.arange(len(values))
        ternary[part] = np.stack(modes, axis=1)[chosen, choice]
        trailers[part] = (np.stack(payloads, axis=1)[chosen, choice] << 2) | choice.astype(np.uint16)
    return np.column_stack((pack_ternary(ternary), trailers & 255, trailers >> 8)).astype(np.uint8)


def _q_scores(xp, x, w, amplitudes, ratio):
    a = amplitudes[:, :, None]
    b = a * ratio
    twice = 2 * xp.abs(x[:, None])
    return (xp.maximum(xp.maximum(a * (twice - a), b * (twice - b)), a * 0) * w[:, None]).sum(-1)


def _quinary(matrix, importance, table, ratio, method, device, width):
    from src.formats.codec import _blocks

    x, w = _blocks(matrix, width), _blocks(importance, width)
    codes = np.empty(len(x), dtype=np.uint16)
    digits = np.empty(x.shape, dtype=np.uint8)
    step = max(16, min(4096, 850_000 // (width * len(table)))) if method == "exact" else 4096
    for start in range(0, len(x), step):
        part = slice(start, start + step)
        normalized, weights, norm = _normalise(x[part], w[part])
        candidates = np.broadcast_to(np.arange(len(table)), (len(normalized), len(table))) if method == "exact" else _proposals(normalized, weights, norm, table, ratio)
        amps = (table[candidates] / norm).clip(max=2)
        scores = _backend(normalized, weights, device, _q_scores, amps, ratio)
        best = candidates[np.arange(len(normalized)), scores.argmax(1)]
        scale = table[best, None] / norm
        magnitude = np.abs(normalized)
        level = ((magnitude > scale / 2).astype(np.int8)
                 + (magnitude > scale * (1 + ratio) / 2).astype(np.int8))
        digits[part] = 2 + level * np.sign(normalized) * (weights > 0) * (scale > 0)
        codes[part] = best
    return digits, codes


def _vector_exact(x, w, scales, book, device):
    def evaluate(xp, values, weight, amplitudes, vectors):
        a = (values * weight) @ vectors.T
        b = weight @ (vectors * vectors).T
        s = amplitudes[..., None, None]
        gains = s * (2 * a[:, None] - s * b[:, None])
        ids = gains.argmax(-1)
        if xp is np:
            scores = np.take_along_axis(gains, ids[..., None], axis=-1)[..., 0]
            chosen = scores.sum(-1).argmax(1)
            return np.column_stack((chosen, ids[np.arange(len(values)), chosen]))
        scores = gains.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        chosen = scores.sum(-1).argmax(1)
        return xp.cat((chosen[:, None], ids[xp.arange(len(values), device=ids.device), chosen]), dim=1)

    return _backend(x, w, device, evaluate, scales, book)


def _vector_shortlist(x, w, scales, book, neighbors, ratio, device):
    def evaluate(xp, values, weight, amplitudes, vectors, lut):
        s = amplitudes[..., None, None]
        magnitude = xp.abs(values[:, None])
        if xp is np:
            digit = 2 + xp.sign(values[:, None]).astype(np.int32) * ((magnitude > s / 2).astype(np.int32)
                    + (magnitude > s * (1 + ratio) / 2).astype(np.int32))
            ideal = (digit * POWERS).sum(-1)
            ids = lut[ideal]
        else:
            digit = 2 + xp.sign(values[:, None]).int() * ((magnitude > s / 2).int()
                    + (magnitude > s * (1 + ratio) / 2).int())
            ideal = (digit * xp.tensor([1, 5, 25, 125, 625], device=values.device)).sum(-1)
            ids = lut[ideal].long()
        levels = vectors[ids] * s[..., None]
        gain = ((levels * (2 * values[:, None, :, None, :] - levels)) * weight[:, None, :, None, :]).sum(-1)
        best = gain.argmax(-1)
        if xp is np:
            scores = np.take_along_axis(gain, best[..., None], axis=-1)[..., 0]
            chosen = scores.sum(-1).argmax(1)
            idx = np.take_along_axis(ids, best[..., None], axis=-1)[..., 0]
            return np.column_stack((chosen, idx[np.arange(len(values)), chosen]))
        scores = gain.gather(-1, best.unsqueeze(-1)).squeeze(-1)
        chosen = scores.sum(-1).argmax(1)
        idx = ids.gather(-1, best.unsqueeze(-1)).squeeze(-1)
        return xp.cat((chosen[:, None], idx[xp.arange(len(values), device=idx.device), chosen]), dim=1)

    return _backend(x.astype(np.float32), w.astype(np.float32), device, evaluate,
                    scales.astype(np.float32), book.astype(np.float32), neighbors)


def _vector(matrix, importance, table, book, ratio, method, device):
    from src.formats.codec import _blocks
    from .vector_books import shortlist

    x, w = _blocks(matrix, 40), _blocks(importance, 40)
    exact = method == "exact"
    neighbors = None if exact else shortlist(book.astype("<f4").tobytes(), ratio, 6)
    step = 16 if exact else 2048
    indices = np.empty((len(x), 8), dtype=np.uint16)
    scales = np.empty(len(x), dtype=np.uint8)
    zero = np.flatnonzero((book == 0).all(1))
    for start in range(0, len(x), step):
        part = slice(start, start + step)
        y, weights, norm = _normalise(x[part], w[part])
        candidates = np.broadcast_to(np.arange(len(table)), (len(y), len(table))) if exact else _proposals(y, weights, norm, table, ratio)
        # Positive scale tables may span the entire FP32 exponent range.
        # Use FP64 in the exhaustive path. Bound the shortlist scale by a safe
        # limit derived from the smallest nonzero coefficient in the codebook.
        amplitude = table[candidates] / norm
        magnitude = np.abs(book[book != 0])
        if not exact and len(magnitude):
            amplitude = np.minimum(amplitude, 2 / float(magnitude.min()))
        y = y.reshape(-1, 8, 5)
        weights = weights.reshape(y.shape)
        if exact:
            best = _vector_exact(y, weights, amplitude, book, device)
        else:
            best = _vector_shortlist(y, weights, amplitude, book, neighbors, ratio, device)
        code = candidates[np.arange(len(y)), best[:, 0]]
        assignment = best[:, 1:]
        if not exact:
            # Fit the shared scale for the chosen directions, then reassign
            # against the nearest serialized scale and keep the lower SSE.
            directions = book[assignment]
            l2 = (weights * directions**2).sum((1, 2))
            optimum = (weights * y * directions).sum((1, 2)) / np.maximum(l2, 1e-30)
            refined = nearest(optimum * norm[:, 0], table)
            rscale = table[refined, None] / norm
            attempt = _vector_shortlist(y, weights, rscale, book, neighbors, ratio, device)[:, 1:]
            before = (weights * (y - directions * (table[code, None, None] / norm[:, :, None]))**2).sum((1, 2))
            after = (weights * (y - book[attempt] * rscale[:, :, None])**2).sum((1, 2))
            better = after < before
            code[better], assignment[better] = refined[better], attempt[better]
        if len(zero):
            assignment[(weights == 0).all(-1)] = zero[0]
            code[(weights == 0).all((1, 2))] = 0
        indices[part], scales[part] = assignment, code
    return indices, scales


def encode_second_gen(shape, matrix, weights, name, *, scale, ratio, learned, global_scale, method,
                      device, ratio_group, vector_book, profile, mode_tile, complexity):
    from src.formats.codec import Encoded
    from src.formats.quinary import pack_quinary

    if method not in {"fast", "exact"} or not np.isfinite(ratio).all() or (np.asarray(ratio) < 1).any():
        raise ValueError("invalid second-generation search method or ratio")
    rows, columns = matrix.shape
    width = QUINARY.get(name, (40, 8))[0]
    count = math.ceil(columns / width)
    ratios = np.asarray(ratio, dtype=np.float64)
    prefix = b""
    if ratios.ndim:
        if ratios.shape != (rows,) or ratio_group < 1 or not np.isin(ratios, RATIOS).all():
            raise ValueError("invalid grouped ratios")
        grouped = ratios[::ratio_group]
        if not np.array_equal(np.repeat(grouped, ratio_group)[:rows], ratios):
            raise ValueError("each channel group must share a ratio")
        prefix = np.searchsorted(np.sort(RATIOS), grouped).astype(np.uint8).tobytes()
        partitions = [(ratios == chosen, chosen) for chosen in np.unique(ratios)]
    else:
        partitions = [(slice(None), float(ratios))]
    vectors, vector_dtype = b"", "i1"
    if name == "mxt2-h2-cb":
        from .vector_books import legacy_book

        book = legacy_book() if vector_book is None else np.asarray(vector_book)
        vector_dtype = "<f2" if book.dtype.kind == "f" else "i1"
        if (book.shape != (512, 5) or not np.isfinite(book).all()
                or (vector_dtype == "i1" and ((book < -2).any() or (book > 2).any()))):
            raise ValueError("expected a valid 512 by 5 vector book")
        vectors = book.astype(vector_dtype).tobytes()
        book = vector_table(Encoded(shape, name, b"", vectors=vectors, vector_dtype=vector_dtype))
    if name == "mxt2-da2" or name == "mxt2-h2-cb":
        data = np.empty((rows, count, 10), dtype=np.uint8)
    else:
        digits = np.empty((rows, count, width), dtype=np.uint8)
        codes = np.empty((rows, count), dtype=np.uint16)
    for mask, chosen in partitions:
        x, importance = matrix[mask], weights[mask]
        if name == "mxt2-da2":
            data[mask] = _adaptive(x, importance, chosen, method, device, profile, mode_tile,
                                   complexity, global_scale).reshape(-1, count, 10)
        elif name == "mxt2-h2-cb":
            values = coefficients(book, chosen) if vector_dtype == "i1" else book
            assignment, scales = _vector(x, importance, scale_table(scale, learned) * global_scale,
                                         values, chosen, method, device)
            data[mask] = np.frombuffer(vector_records(assignment, scales), dtype=np.uint8).reshape(-1, count, 10)
        else:
            values, levels = _quinary(x, importance, quinary_scales(name, scale, learned, global_scale),
                                      chosen, method, device, width)
            digits[mask], codes[mask] = values.reshape(-1, count, width), levels.reshape(-1, count)
    payload = data.tobytes() if name in {"mxt2-da2", "mxt2-h2-cb"} else pack_quinary(name, digits.reshape(-1, width), codes.ravel())
    learned_values = tuple(scale_table(scale, learned)) if scale == "learned" and name != "mxt2-da2" else ()
    return Encoded(shape, name, prefix + payload, scale, float(ratios) if not ratios.ndim else 2., global_scale,
                   bool(ratios.ndim), learned_values, ratio_group if ratios.ndim else 1, profile, vectors, vector_dtype)
