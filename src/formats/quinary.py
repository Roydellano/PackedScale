"""Base-five microscaling layouts and numerical H2.8 conversion."""

from dataclasses import replace
import math

import numpy as np

from .packing import pack_pairs12, pack_words, unpack_pairs12, unpack_ternary, unpack_words
from .scales import RATIOS, decode_scales, scale_table

QUINARY = {"mxq-2.4": (10, 0), "mxq-2.5": (80, 8), "mxq-2.6": (40, 8), "mxq-2.7": (40, 12)}
POWERS = 5 ** np.arange(5, dtype=np.uint16)
DIGITS = (np.arange(3125, dtype=np.uint16)[:, None] // POWERS % 5).astype(np.uint8)


def group_words(digits):
    return digits.astype(np.uint16).reshape(len(digits), -1, 5) @ POWERS


def quinary_scales(name, scale, learned, global_scale):
    bits = QUINARY[name][1]
    if bits == 0:
        return np.array([global_scale])
    if bits == 12:
        return np.exp2((np.arange(4096, dtype=np.float64) - 3072) / 128) * global_scale
    return scale_table(scale, learned) * global_scale


def pack_quinary(name, digits, codes):
    words = group_words(digits)
    size = QUINARY[name][1]
    if size == 12:
        return pack_words(np.column_stack((words, codes)), 12).tobytes()
    packed = pack_pairs12(words)
    if size == 8:
        packed = np.column_stack((packed, codes.astype(np.uint8)))
    return packed.tobytes()


def quinary_fields(encoded, count, offset=0):
    width, bits = QUINARY[encoded.format]
    data = encoded.payload[offset:]
    packed_bytes = width // 5 * 12 // 8
    if bits == 12:
        words = unpack_words(data, 12, count * (width // 5 + 1)).reshape(count, -1)
        words, codes = words[:, :-1], words[:, -1]
    else:
        payload = np.frombuffer(data, dtype=np.uint8).reshape(count, packed_bytes + bits // 8)
        words = unpack_pairs12(payload[:, :packed_bytes])
        codes = payload[:, -1] if bits else np.zeros(count, dtype=np.uint8)
    if (words >= len(DIGITS)).any():
        raise ValueError("invalid base-five word")
    return DIGITS[words].reshape(count, width), codes


def canonicalize_zero_scales(encoded):
    """Repack redundant zero-scale blocks without changing numerical values."""
    from .codec import _shape, ratio_prefix

    width, bits = QUINARY[encoded.format]
    if bits != 8 or scale_table(encoded.scale, encoded.learned)[0] != 0:
        return encoded, 0
    rows, cols = _shape(encoded.shape)
    count = rows * math.ceil(cols / width)
    offset, _ = ratio_prefix(encoded, count, rows)
    record_width = width // 5 * 12 // 8 + 1
    records = np.frombuffer(encoded.payload, dtype=np.uint8, offset=offset).reshape(count, record_width)
    canonical = pack_quinary(encoded.format, np.full((1, width), 2, dtype=np.uint8), np.zeros(1, dtype=np.uint8))
    canonical = np.frombuffer(canonical, dtype=np.uint8)
    zero = np.flatnonzero(records[:, -1] == 0)
    changed = zero[(records[zero] != canonical).any(1)]
    if not len(changed):
        return encoded, 0
    records = records.copy()
    records[changed] = canonical
    payload = encoded.payload[:offset] + records.tobytes()
    return replace(encoded, payload=payload), len(changed)


def reconstruct_quinary(encoded, rows, cols):
    from .codec import ratio_prefix

    width, bits = QUINARY[encoded.format]
    count = rows * math.ceil(cols / width)
    offset, ratios = ratio_prefix(encoded, count, rows)
    digits, codes = quinary_fields(encoded, count, offset)
    if bits == 8:
        scales = decode_scales(codes, encoded.scale, encoded.learned)
    elif bits == 12:
        scales = np.exp2((codes.astype(np.float64) - 3072) / 128)
    else:
        scales = np.ones(count)
    high = (digits == 0) | (digits == 4)
    amplitudes = scales[:, None] * np.where(high, ratios, 1) * encoded.global_scale
    return np.sign(digits.astype(np.int8) - 2) * amplitudes


def quinary_block(encoded, row, block):
    """Decode one in-row block by offset, retaining its zero end padding."""
    from .codec import _shape

    rows, cols = _shape(encoded.shape)
    width, bits = QUINARY[encoded.format]
    stride = math.ceil(cols / width)
    if not (0 <= row < rows and 0 <= block < stride):
        raise IndexError("quinary block is outside the tensor")
    ratio = encoded.ratio
    prefix = 0
    if encoded.per_channel:
        if type(encoded.ratio_group) is not int or encoded.ratio_group < 1:
            raise ValueError("invalid ratio group size")
        prefix = math.ceil(rows / encoded.ratio_group)
        if len(encoded.payload) < prefix:
            raise ValueError("truncated ratio prefix")
        code = encoded.payload[row // encoded.ratio_group]
        if code >= len(RATIOS):
            raise ValueError("invalid ratio index")
        ratio = sorted(RATIOS)[code]
    size = width // 5 * 12 + bits
    offset, shift = divmod((row * stride + block) * size, 8)
    nbytes = math.ceil(size / 8)
    data = encoded.payload[prefix + offset:prefix + offset + nbytes]
    if len(data) != nbytes:
        raise ValueError("truncated quinary block")
    if shift or size % 8:
        word = (int.from_bytes(data, "little") >> shift) & ((1 << size) - 1)
        data = word.to_bytes(nbytes, "little")
    packet = replace(encoded, shape=(1, width), payload=data, per_channel=False, ratio=ratio, ratio_group=1)
    return reconstruct_quinary(packet, 1, width)[0]


def convert_h28(encoded):
    """Map all H2.8 fields to one quinary digit per reconstructed weight."""
    from .codec import _hierarchical_fields, _shape, ratio_prefix

    if encoded.format != "mxt-h2.8":
        raise ValueError("numerical conversion requires an MXT-H2.8 packet")
    rows, cols = _shape(encoded.shape)
    count = rows * math.ceil(cols / 40)
    packed, scales, modifiers, _ = _hierarchical_fields(encoded, count, rows)
    amplitudes = decode_scales(scales, encoded.scale, encoded.learned)
    trits = unpack_ternary(packed)
    digits = (2 + trits * (1 + modifiers.astype(np.int8))).astype(np.uint8)
    digits[amplitudes == 0] = 2
    offset, _ = ratio_prefix(encoded, count, rows)
    payload = encoded.payload[:offset] + pack_quinary("mxq-2.6", digits, scales)
    return replace(encoded, format="mxq-2.6", payload=payload)
