"""On-disk code tables used by the experiments."""

import numpy as np


def unsigned_float(exponent_bits, mantissa_bits):
    codes = np.arange(256)
    exponent = codes >> mantissa_bits
    fraction = (codes % (1 << mantissa_bits)) / (1 << mantissa_bits)
    bias = (1 << (exponent_bits - 1)) - 1
    return np.where(exponent == 0, fraction * 2.0 ** (1 - bias),
                    np.ldexp(1.0 + fraction, exponent - bias))


SCALE_NAMES = ("e8m0", "e5m3", "e4m4", "log8", "learned")
RATIOS = (1.25, 1.5, 2**0.5, 2.0, 8**0.5, 3.0, 4.0, 6.0, 8.0)


def scale_table(name, learned=None):
    if name == "e8m0":
        return np.exp2(np.arange(255, dtype=np.float64) - 127)
    if name == "e5m3":
        return unsigned_float(5, 3)
    if name == "e4m4":
        return unsigned_float(4, 4)
    if name == "log8":
        return np.exp2((np.arange(256, dtype=np.float64) - 192) / 8)
    if name == "learned":
        values = np.asarray(learned, dtype="<f4").astype(np.float64)
        if (values.shape != (256,) or not np.isfinite(values).all()
                or values[0] <= 0 or np.any(np.diff(values) < 0)):
            raise ValueError("learned scales must be 256 sorted, finite positive FP32 values")
        return values
    raise ValueError(f"unknown scale representation {name}")


def nearest(values, table, *, ties_even=False):
    right = np.searchsorted(table, values).clip(0, len(table) - 1)
    left = (right - 1).clip(0)
    lower = values - table[left]
    upper = table[right] - values
    choose_right = lower > upper
    if ties_even:
        choose_right |= (lower == upper) & (right % 2 == 0)
    return np.where(choose_right, right, left)


def decode_scales(codes, name, learned=None):
    table = scale_table(name, learned)
    codes = np.asarray(codes)
    if codes.dtype.kind not in "ui" or np.any(codes < 0) or np.any(codes >= len(table)):
        raise ValueError("invalid scale code")
    return table[codes]


def encode_scales(values, name, learned=None):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("scales must be finite and nonnegative")
    return nearest(values, scale_table(name, learned)).astype(np.uint8)


def fit_codebook(training_weights, block=40):
    """Density-adapted positive codebook from separate training-block RMS values."""
    data = np.asarray(training_weights, dtype=np.float64).ravel()
    data = data[:data.size // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(data ** 2, axis=1))
    rms = rms[np.isfinite(rms) & (rms > 0)]
    if not len(rms):
        raise ValueError("codebook fitting requires nonzero finite training blocks")
    return 2 ** np.quantile(np.log2(rms), np.linspace(0, 1, 256))
