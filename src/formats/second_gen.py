"""Binary layout and scale tables for the adaptive and vector 80-bit formats."""

import math

import numpy as np

from .packing import pack_words, unpack_ternary, unpack_words
from .scales import decode_scales

GROUPS = (40, 20, 10, 5)
ADAPTIVE_PROFILES = ("reference", "local", "split")


def adaptive_tables(profile):
    if profile not in ADAPTIVE_PROFILES:
        raise ValueError("unknown DA2 scale profile")
    one = np.exp2((np.arange(16384) - 12288) / 512)
    two = np.exp2((np.arange(128) - 96) / 8)
    offsets = np.arange(4)[:, None]
    slots = np.arange(8)[None, :]
    palettes = np.exp2(-11 + 1.5 * offsets + .75 * slots if profile == "local" else -10 + 2 * offsets + slots)
    shared = np.exp2((np.arange(64) - 48) / 4)
    return one, two, palettes, shared


def adaptive_words(payload, count):
    records = np.frombuffer(payload, dtype=np.uint8).reshape(count, 10)
    trailer = records[:, 8].astype(np.uint16) | records[:, 9].astype(np.uint16) << 8
    return records[:, :8], trailer & 3, trailer >> 2


def vector_records(indices, scales):
    words = pack_words(indices.astype(np.uint16), 9).reshape(-1, 9)
    return np.column_stack((words, scales.astype(np.uint8))).tobytes()


def vector_fields(payload, count):
    rows = np.frombuffer(payload, dtype=np.uint8).reshape(count, 10)
    indices = unpack_words(rows[:, :9].tobytes(), 9, count * 8).reshape(count, 8)
    return indices, rows[:, 9]


def coefficients(book, ratios):
    return np.where(np.abs(book) == 2, np.sign(book) * ratios, book)


def vector_table(encoded):
    if encoded.vector_dtype not in {"i1", "<f2"}:
        raise ValueError("unsupported vector coefficient representation")
    values = np.frombuffer(encoded.vectors, dtype=encoded.vector_dtype)
    if len(values) != 2560 or not np.isfinite(values).all():
        raise ValueError("a vector codebook must contain 512 finite five-dimensional vectors")
    table = values.reshape(512, 5)
    if not (table == 0).all(axis=1).any():
        raise ValueError("a vector codebook must include the zero vector")
    if encoded.vector_dtype == "i1" and (np.abs(table.astype(np.int16)) > 2).any():
        raise ValueError("integer vector symbols must be -2..2")
    return table


def reconstruct(encoded, rows, cols):
    from .codec import ratio_prefix

    count = rows * math.ceil(cols / 40)
    offset, ratio = ratio_prefix(encoded, count, rows)
    if encoded.format == "mxt2-h2-cb":
        idx, codes = vector_fields(encoded.payload[offset:], count)
        table = vector_table(encoded)
        vectors = table[idx].reshape(count, 40)
        if encoded.vector_dtype == "i1":
            vectors = coefficients(vectors, ratio)
        amplitudes = decode_scales(codes, encoded.scale, encoded.learned) * encoded.global_scale
        return vectors * amplitudes[:, None]

    packed, modes, payload = adaptive_words(encoded.payload[offset:], count)
    one, two, palette, shared = adaptive_tables(encoded.profile)
    decoded = np.empty((count, 40), dtype=np.float64)
    ternary = unpack_ternary(packed)
    for mode, width in enumerate(GROUPS):
        select = modes == mode
        word = payload[select]
        selected_ratio = ratio[select] if isinstance(ratio, np.ndarray) else ratio
        if mode == 0:
            amplitudes = one[word, None]
        elif mode == 1 and encoded.profile == "split":
            halves = word[:, None] >> np.array([0, 7])
            base = shared[halves & 63]
            amplitudes = np.stack((base, base * np.where(halves & 64, selected_ratio, 1.)), axis=-1).reshape(-1, 4)
            width = 10
        elif mode == 1:
            amplitudes = two[(word[:, None] >> np.array([0, 7])) & 127]
        elif mode == 2:
            amplitudes = palette[word[:, None] & 3, (word[:, None] >> np.array([2, 5, 8, 11])) & 7]
        else:
            modifiers = (word[:, None] >> np.arange(6, 14)) & 1
            amplitudes = shared[(word & 63), None] * np.where(modifiers, selected_ratio, 1.)
        decoded[select] = ternary[select] * np.repeat(amplitudes, width, axis=1) * encoded.global_scale
    return decoded
