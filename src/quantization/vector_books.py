"""Construction and bounded nearest-neighbor tables for five-weight codebooks."""

from functools import lru_cache

import numpy as np

from src.formats.quinary import DIGITS, POWERS
from src.formats.second_gen import coefficients

ALPHABET = DIGITS.astype(np.int8) - 2
ZERO = int(np.full(5, 2) @ POWERS)


def _ids(vectors):
    return (vectors.astype(np.int16) + 2) @ POWERS


def legacy_book(order=None):
    ternary = ((np.arange(243)[:, None] // (3 ** np.arange(5)) % 3) - 1).astype(np.int8)
    legal = np.unique(np.concatenate((_ids(ternary), _ids(2 * ternary))))
    ranking = np.arange(len(ALPHABET)) if order is None else np.asarray(order)
    extras = ranking[~np.isin(ranking, legal)][:512 - len(legal)]
    return ALPHABET[np.concatenate(([ZERO], legal[legal != ZERO], extras))]


def _distances(x, weights, candidates):
    return ((x * x * weights).sum(axis=1, keepdims=True)
            - 2. * ((x * weights) @ candidates.T) + weights @ (candidates * candidates).T)


def fit_vector_book(vectors, importance, *, strategy="frequency", ratio=2., seed=1729, limit=768):
    x = np.asarray(vectors, dtype=np.float32)
    w = np.asarray(importance, dtype=np.float32)
    if (x.ndim != 2 or x.shape[1] != 5 or x.shape != w.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any() or limit < 1):
        raise ValueError("invalid five-dimensional codebook training data")
    ideal = np.sign(x) * ((np.abs(x) > .5).astype(np.int8) + (np.abs(x) > (1 + ratio) / 2).astype(np.int8))
    ids = _ids(ideal).astype(int)
    frequency = np.bincount(ids, weights=w.sum(axis=1), minlength=len(ALPHABET))
    rank = np.argsort(-frequency, kind="stable")
    if strategy == "legacy":
        return legacy_book(rank)
    if strategy == "frequency":
        return ALPHABET[np.concatenate(([ZERO], rank[rank != ZERO][:511]))]
    if strategy == "structured":
        # Mirrored IDs add to 3124. Reserve index 0 and the last index for zero.
        positive = np.arange(ZERO + 1, len(ALPHABET))
        mirror = len(ALPHABET) - 1 - positive
        score = (frequency[positive] + frequency[mirror]) / (1 + (ALPHABET[positive] != 0).sum(1) / 8)
        ids = positive[np.argsort(-score, kind="stable")][:255]
        return ALPHABET[np.concatenate(([ZERO], ids, len(ALPHABET) - 1 - ids, [ZERO]))]

    rng = np.random.default_rng(seed)
    sample = rng.choice(len(x), size=min(limit, len(x)), replace=False)
    x, w = x[sample], w[sample]
    alphabet = coefficients(ALPHABET, ratio).astype(np.float32)
    if strategy == "distortion":
        # Greedy facility location. Limit the temporary distance matrix by
        # sampling real vectors and keep a frequency fallback after convergence.
        active = np.unique(np.concatenate(([ZERO], rank[:1024], _ids(ideal[sample]).astype(int))))
        costs = _distances(x, w, alphabet[active])
        best = costs[:, np.searchsorted(active, ZERO)].copy()
        selected = [ZERO]
        while len(selected) < 512:
            improvement = (best[:, None] - costs).clip(min=0).sum(0)
            index = improvement.argmax()
            if improvement[index] <= 0:
                break
            selected.append(int(active[index]))
            best = np.minimum(best, costs[:, index])
        missing = rank[~np.isin(rank, selected)][:512 - len(selected)]
        return ALPHABET[np.concatenate((selected, missing))]
    if strategy == "float":
        centers = alphabet[np.concatenate(([ZERO], rank[rank != ZERO][:511]))].copy()
        for _ in range(10):
            assignment = _distances(x, w, centers).argmin(1)
            total, mass = np.zeros_like(centers), np.zeros_like(centers)
            np.add.at(total, assignment, x * w)
            np.add.at(mass, assignment, w)
            np.divide(total, mass, out=centers, where=mass > 0)
            centers[0] = 0
            centers = centers.astype(np.float16).astype(np.float32)
        return centers.astype("<f2")
    raise ValueError(f"unknown codebook strategy {strategy}")


@lru_cache(maxsize=24)
def shortlist(data, ratio, k):
    table = np.frombuffer(data, dtype="<f4").reshape(512, 5)
    alphabet = coefficients(ALPHABET, ratio).astype(np.float32)
    diff = _distances(alphabet, np.ones_like(alphabet), table)
    # Stable ties are by codebook index. Sorting here amortizes across the tensor.
    return np.argsort(diff, axis=1, kind="stable")[:, :k].astype(np.int16)
