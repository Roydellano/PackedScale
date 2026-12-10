"""Function-preserving paired input and weight transforms for linear layers."""

import math

import numpy as np


def transform(kind, width, *, block=64, seed=1729, importance=None):
    import torch

    if kind in {"permutation", "activation-grouping"}:
        if kind == "permutation":
            order = np.random.default_rng(seed).permutation(width)
        else:
            if importance is None or np.shape(importance) != (width,):
                raise ValueError("activation grouping requires one second moment per input channel")
            order = np.argsort(-np.asarray(importance), kind="stable")

        def apply_permutation(values):
            return values.index_select(-1, torch.as_tensor(order, device=values.device))

        return apply_permutation, {"index_count": width, "index_bytes_if_explicit": width * 4}
    if block < 2 or width % block or (kind == "hadamard" and block & (block - 1)):
        raise ValueError("block width must divide the projection and Hadamard width must be a power of two")
    if kind == "orthogonal":
        matrix = np.random.default_rng(seed).normal(size=(block, block))
        matrix, r = np.linalg.qr(matrix)
        matrix *= np.sign(np.diag(r))

        def apply_rotation(values):
            operator = torch.as_tensor(matrix, device=values.device, dtype=values.dtype)
            return (values.reshape(-1, block) @ operator).reshape_as(values)

        return apply_rotation, {"fma_per_token": width * block, "matrix_bytes_if_explicit": block**2 * 4}
    if kind != "hadamard":
        raise ValueError(f"unknown transform {kind}")

    def apply_hadamard(values):
        flat = values.reshape(-1, block)
        for span in (2**i for i in range(block.bit_length() - 1)):
            pair = flat.reshape(-1, 2, span)
            a, b = pair.unbind(dim=1)
            flat = torch.stack((a + b, a - b), dim=1).reshape(-1, block)
        return flat.reshape_as(values) / math.sqrt(block)

    return apply_hadamard, {"additions_per_token": width * (block.bit_length() - 1), "matrix_bytes_if_explicit": 0}
