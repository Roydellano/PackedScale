"""Little-endian base-3 codes and auxiliary bit streams."""

import numpy as np

POWERS = np.array([1, 3, 9, 27, 81], dtype=np.int16)
TERNARY_LUT = ((np.arange(243)[:, None] // POWERS % 3) - 1).astype(np.int8)


def pack_ternary(values):
    values = np.asarray(values)
    if not values.ndim or values.shape[-1] % 5 or not np.isin(values, [-1, 0, 1]).all():
        raise ValueError("expected a multiple of five ternary values along the last axis")
    return ((values.astype(np.int16).reshape(*values.shape[:-1], -1, 5) + 1)
            @ POWERS).astype(np.uint8)


def unpack_ternary(codes):
    codes = np.asarray(codes)
    if codes.dtype.kind not in "ui" or np.any(codes < 0) or np.any(codes > 242):
        raise ValueError("invalid base-3 packed byte")
    return TERNARY_LUT[codes].reshape(*codes.shape[:-1], codes.shape[-1] * 5)


def pack_bits(values, width):
    shifts = np.arange(width, dtype=np.uint8)
    return np.packbits((np.asarray(values, dtype=np.uint8)[..., None] >> shifts) & 1,
                       bitorder="little").tobytes()


def unpack_bits(data, width, count):
    if len(data) != (width * count + 7) // 8:
        raise ValueError("incorrect bit stream length")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits[count * width:].any():
        raise ValueError("nonzero padding bits")
    return bits[:count * width].reshape(count, width) @ (1 << np.arange(width, dtype=np.uint8))


def pack_words(values, width):
    """Pack unsigned words up to sixteen bits, least-significant bit first."""
    values = np.asarray(values)
    if not 1 <= width <= 16 or values.dtype.kind not in "ui" or np.any(values < 0) or np.any(values >= 1 << width):
        raise ValueError("invalid packed word")
    shifts = np.arange(width, dtype=np.uint16)
    fields = (values.astype(np.uint16)[..., None] >> shifts) & 1
    return np.packbits(fields, bitorder="little")


def unpack_words(data, width, count):
    if not 1 <= width <= 16 or count < 0 or len(data) != (width * count + 7) // 8:
        raise ValueError("invalid packed word stream")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits[count * width:].any():
        raise ValueError("nonzero padding bits")
    return bits[:count * width].reshape(count, width) @ (1 << np.arange(width, dtype=np.uint16))


def pack_pairs12(values):
    values = np.asarray(values)
    if values.shape[-1] % 2 or values.dtype.kind not in "ui" or (values < 0).any() or (values > 4095).any():
        raise ValueError("expected pairs of 12-bit words")
    a, b = values[..., ::2].astype(np.uint16), values[..., 1::2].astype(np.uint16)
    triples = np.stack((a, (a >> 8) | (b << 4), b >> 4), axis=-1).astype(np.uint8)
    return triples.reshape(*values.shape[:-1], -1)


def unpack_pairs12(values):
    values = np.asarray(values, dtype=np.uint8)
    if values.shape[-1] % 3:
        raise ValueError("expected complete 12-bit word pairs")
    words = values.astype(np.uint16).reshape(*values.shape[:-1], -1, 3)
    return np.stack((words[..., 0] | (words[..., 1] & 15) << 8,
                     (words[..., 1] >> 4) | words[..., 2] << 4), axis=-1).reshape(*values.shape[:-1], -1)
