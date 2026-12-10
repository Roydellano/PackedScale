"""Blockwise second-order search over 10-byte microscaling superblocks."""

import math

import numpy as np

from src.formats.codec import ADAPTIVE_FORMAT, VECTOR_FORMAT, Encoded, dequantize, quantize

BLOCK_WIDTHS = (40, 80, 160, 320, 640)
SUPERBLOCK = 40


def covariance_blocks(activations, width):
    """Return a sum of outer products for each contiguous feature block."""
    import torch.nn.functional as F

    x = activations.reshape(-1, activations.shape[-1]).float()
    x = F.pad(x, (0, -x.shape[-1] % width)).reshape(len(x), -1, width).transpose(0, 1)
    return x.transpose(-2, -1) @ x


def _panel(weights, covariance, damp, order, sweeps, options):
    size = weights.shape[1]
    h = np.asarray(covariance[:size, :size], dtype=np.float64)
    h = (h + h.T) / 2
    regularized = h + np.eye(size) * max(np.diag(h).mean() * damp, 1e-12)
    starts = range(0, size, SUPERBLOCK)
    groups = [np.arange(start, min(start + SUPERBLOCK, size)) for start in starts]
    sequence = sorted(range(len(groups)), key=lambda i: -np.diag(h)[groups[i]].mean()) if order else range(len(groups))
    permutation = np.concatenate([groups[i] for i in sequence])
    reordered = regularized[np.ix_(permutation, permutation)]
    chol = np.linalg.cholesky(reordered)
    inverse_chol = np.linalg.solve(chol, np.eye(size))
    inverse = inverse_chol.T @ inverse_chol
    upper = np.linalg.cholesky((inverse + inverse.T) / 2).T
    working = weights[:, permutation].astype(np.float64)
    bytes_by_group = np.empty((len(weights), len(groups), 10), dtype=np.uint8)
    decoded = np.empty_like(weights, dtype=np.float64)
    start = 0
    for i in sequence:
        cols = groups[i]
        stop = start + len(cols)
        sub = slice(start, stop)
        packet = quantize(working[:, sub], importance=np.diag(reordered)[sub], **options)
        q = dequantize(packet)
        bytes_by_group[:, i] = np.frombuffer(packet.payload, dtype=np.uint8).reshape(-1, 10)
        decoded[:, cols] = q
        if stop < size:
            residual = working[:, sub] - q
            correction = np.linalg.solve(upper[sub, sub].T, residual.T).T
            working[:, stop:] -= correction @ upper[sub, stop:]
        start = stop

    # Refine against the undamped covariance. Each accepted replacement reduces
    # the actual block objective and reassigns the encodable scale, bits and trits.
    error = decoded - weights
    for _ in range(sweeps):
        for i, cols in enumerate(groups):
            sub_h = h[np.ix_(cols, cols)]
            gradient = error @ h[:, cols]
            q = decoded[:, cols]
            lipschitz = max(np.abs(sub_h).sum(axis=1).max(), 1e-12)
            packet = quantize(q - gradient / lipschitz, **options)
            proposal = dequantize(packet)
            delta = proposal - q
            gain = (delta * (2 * gradient + delta @ sub_h)).sum(axis=1)
            take = gain < 0
            bytes_by_group[take, i] = np.frombuffer(packet.payload, dtype=np.uint8).reshape(-1, 10)[take]
            decoded[np.ix_(take, cols)] = proposal[take]
            error[np.ix_(take, cols)] = proposal[take] - weights[np.ix_(take, cols)]
    return bytes_by_group


def quantize_hessian(weights, covariance, *, block_width=160, damp=.01, activation_order=False,
                     sweeps=1, method="fast", scale="e4m4", ratio=2., device="cpu",
                     codec="mxt-h2", vector_book=None, profile="reference"):
    weights = np.asarray(weights, dtype=np.float32)
    covariance = np.asarray(covariance)
    if (codec not in {"mxt-h2", "mxt2-h2", ADAPTIVE_FORMAT, VECTOR_FORMAT}
            or np.ndim(ratio) != 0 or weights.ndim != 2 or block_width not in BLOCK_WIDTHS
            or not np.isfinite(damp) or damp <= 0
            or sweeps < 0 or covariance.shape != (math.ceil(weights.shape[1] / block_width), block_width, block_width)
            or not np.isfinite(covariance).all()):
        raise ValueError("incompatible matrix, covariance, or Hessian search configuration")
    options = dict(name=codec, scale=scale, ratio=ratio, method=method, device=device,
                   vector_book=vector_book, profile=profile)
    header = quantize(np.zeros((1, 40), dtype=np.float32), **options) if codec == VECTOR_FORMAT else None
    packets = [_panel(weights[:, start:start + block_width], block, damp, activation_order, sweeps, options)
               for start, block in zip(range(0, weights.shape[1], block_width), covariance)]
    return Encoded(weights.shape, codec, np.concatenate(packets, axis=1).tobytes(), scale=scale, ratio=ratio,
                   profile=profile, vectors=header.vectors if header else b"",
                   vector_dtype=header.vector_dtype if header else "i1")


def restrict_blocks(covariance, width, features):
    """Extract finer diagonal blocks from a covariance collected at a common width."""
    source_width = covariance.shape[-1]
    if source_width % width:
        raise ValueError("requested width must divide the collected Hessian width")
    return np.stack([covariance[start // source_width, start % source_width:start % source_width + width,
                                start % source_width:start % source_width + width]
                     for start in range(0, features, width)])
