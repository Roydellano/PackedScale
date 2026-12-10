"""Serializable weight-only formats used by the reference and benchmarks."""

from dataclasses import dataclass
import json
import math
import struct

import numpy as np

from .packing import pack_bits, pack_ternary, unpack_bits, unpack_ternary
from .quinary import QUINARY, reconstruct_quinary
from .scales import RATIOS, decode_scales, nearest, scale_table
from ..quantization.hierarchical import solve_blocks

HIERARCHICAL = {
    "mxt-h1.8": (80, 10), "mxt-h1.9": (40, 10), "mxt-h2": (40, 5),
    "mxt-h2.05": (40, 4), "mxt-h2.3": (40, 2), "mxt-h2.8": (40, 1),
    "mxt2-h2": (40, 5),
}
BASELINES = ("bf16", "mxfp8", "mxfp4", "nvfp4", "t158-absmean", "t158-opt", "mxt-10")
V05_FORMATS = BASELINES + tuple(name for name in HIERARCHICAL if name.startswith("mxt-h"))
VECTOR_FORMAT = "mxt2-h2-cb"
ADAPTIVE_FORMAT = "mxt2-da2"
FORMATS = BASELINES + tuple(HIERARCHICAL) + (ADAPTIVE_FORMAT, VECTOR_FORMAT) + tuple(QUINARY)
RATIO_FORMATS = (*HIERARCHICAL, ADAPTIVE_FORMAT, VECTOR_FORMAT, *QUINARY)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
E4M3 = np.concatenate((np.arange(8) * 2.0 ** -9,
                       np.ldexp(1 + np.arange(8)[None, :] / 8, np.arange(-6, 9)[:, None]).ravel()))[:-1]
MXT10 = np.exp2((np.arange(16) - 15) / 2)
MAGIC = b"MXW1"


@dataclass(frozen=True)
class Encoded:
    shape: tuple
    format: str
    payload: bytes
    scale: str = "e4m4"
    ratio: float = 2.0
    global_scale: float = 1.0
    per_channel: bool = False
    learned: tuple = ()
    ratio_group: int = 1
    profile: str = "reference"
    vectors: bytes = b""
    vector_dtype: str = "i1"
    scalar: dict | None = None
    alphabet: bytes = b""

    def to_bytes(self):
        metadata = {key: val for key, val in vars(self).items()
                    if key not in {"payload", "vectors", "alphabet"} and (key != "scalar" or val is not None)
                    and (key != "ratio_group" or val != 1)
                    and (key != "profile" or val != "reference") and (key != "vector_dtype" or val != "i1")}
        codebook = np.asarray(self.learned, dtype="<f4").tobytes()
        if codebook:
            metadata["learned"] = []
            metadata["codebook_bytes"] = len(codebook)
        if self.vectors:
            metadata["vector_bytes"] = len(self.vectors)
        if self.alphabet:
            metadata["alphabet_bytes"] = len(self.alphabet)
        header = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return MAGIC + struct.pack("<I", len(header)) + header + codebook + self.vectors + self.alphabet + self.payload

    @classmethod
    def from_bytes(cls, data):
        if len(data) < 8 or data[:4] != MAGIC:
            raise ValueError("expected an MXW1 tensor")
        end = 8 + struct.unpack_from("<I", data, 4)[0]
        if end > len(data):
            raise ValueError("truncated tensor header")
        header = json.loads(data[8:end])
        codebook_bytes = header.pop("codebook_bytes", 0)
        vector_bytes = header.pop("vector_bytes", 0)
        alphabet_bytes = header.pop("alphabet_bytes", 0)
        if (codebook_bytes not in (0, 1024) or vector_bytes not in (0, 2560, 5120)
                or type(alphabet_bytes) is not int or alphabet_bytes < 0
                or (alphabet_bytes and header.get("scalar") is None)
                or end + codebook_bytes + vector_bytes + alphabet_bytes > len(data)):
            raise ValueError("invalid tensor codebook length")
        header["shape"] = tuple(header["shape"])
        header["learned"] = tuple(np.frombuffer(data[end:end + codebook_bytes], dtype="<f4").tolist())
        mark = end + codebook_bytes
        book_start = mark + vector_bytes
        payload_start = book_start + alphabet_bytes
        return cls(payload=bytes(data[payload_start:]), vectors=bytes(data[mark:book_start]),
                   alphabet=bytes(data[book_start:payload_start]), **header)


def _shape(shape):
    if any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("expected a nonempty tensor")
    return math.prod(shape[:-1]), shape[-1] if shape else 1


def _blocks(values, width):
    return np.pad(values, ((0, 0), (0, -values.shape[1] % width))).reshape(-1, width)


def _ternary_baseline(blocks, weights, optimized):
    x = np.abs(blocks.astype(np.float64))
    if optimized:
        order = np.argsort(-x, axis=1, kind="stable")
        magnitudes = np.take_along_axis(x, order, axis=1)
        importance = np.take_along_axis(weights, order, axis=1)
        denominator = np.cumsum(importance, axis=1)
        means = np.divide(np.cumsum(magnitudes * importance, axis=1), denominator,
                          out=np.zeros_like(x), where=denominator > 0).astype("<f4").astype(np.float64)
        gains = (2 * np.cumsum(magnitudes * importance, axis=1) - means * denominator) * means
        levels = means[np.arange(len(x)), gains.argmax(axis=1)]
    else:
        total = weights.sum(axis=1)
        levels = np.divide((x * weights).sum(axis=1), total,
                           out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    levels = levels.astype("<f4")
    ternary = np.where((x > levels[:, None] * .5) & (weights > 0), np.sign(blocks), 0)
    return levels.tobytes() + pack_ternary(ternary).tobytes()


def _fp_baseline(blocks, name, global_scale):
    magnitude = np.abs(blocks.astype(np.float64))
    levels = E4M3 if name == "mxfp8" else E2M1
    maxima = magnitude.max(axis=1)
    if name == "nvfp4":
        codes = nearest(maxima / (6 * global_scale), E4M3, ties_even=True)
        scales = E4M3[codes] * global_scale
    else:
        exponent = np.frexp(maxima)[1] - 1 - (8 if name == "mxfp8" else 2)
        codes = np.where(maxima > 0, (exponent + 127).clip(0, 254), 0)
        scales = np.exp2(codes - 127)
    normalized = np.divide(magnitude, scales[:, None], out=np.zeros_like(magnitude),
                           where=scales[:, None] > 0)
    elements = nearest(normalized, levels, ties_even=True).astype(np.uint8)
    width = 8 if name == "mxfp8" else 4
    elements |= np.where((blocks < 0) & (elements > 0), 1 << (width - 1), 0).astype(np.uint8)
    payload = elements.tobytes() if width == 8 else pack_bits(elements, width)
    return codes.astype(np.uint8).tobytes() + payload


def infer_global_scale(values, name):
    maximum = float(np.max(np.abs(values)))
    if name == "nvfp4":
        return max(float(np.float32(maximum / (6 * 448))), float(np.nextafter(np.float32(0), np.float32(1))))
    if name == "mxt-10":
        return maximum or 1.0
    if name == "mxq-2.4":
        return float(np.mean(np.abs(values), dtype=np.float64)) or 1.0
    return 1.0


def bf16_bits(values):
    raw = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype("<u2")


def quantize(values, name="mxt-h2", *, scale="e4m4", ratio=2.0, importance=None,
             learned=None, global_scale=None, method="exact", device="cpu", ratio_group=1,
             vector_book=None, profile="reference", mode_tile=1, complexity=0.):
    values = np.asarray(values, dtype=np.float32)
    if name not in FORMATS or not np.isfinite(values).all():
        raise ValueError("expected a supported format and finite FP32 weights")
    rows, cols = _shape(values.shape)
    matrix = values.reshape(rows, cols)
    if global_scale is None:
        global_scale = infer_global_scale(matrix, name)
    global_scale = float(global_scale)
    if not np.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global scale must be finite and positive")
    if name == "bf16":
        return Encoded(values.shape, name, bf16_bits(matrix).tobytes())
    if name in {"mxfp8", "mxfp4", "nvfp4"}:
        width = 16 if name == "nvfp4" else 32
        payload = _fp_baseline(_blocks(matrix, width), name, global_scale)
        return Encoded(values.shape, name, payload, global_scale=global_scale)
    weights = np.ones_like(matrix) if importance is None else np.broadcast_to(importance, values.shape)
    weights = np.asarray(weights, dtype=np.float64).reshape(matrix.shape)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("importance must be finite and nonnegative")
    if name in {"t158-absmean", "t158-opt"}:
        payload = _ternary_baseline(_blocks(matrix, 160), _blocks(weights, 160), name == "t158-opt")
        return Encoded(values.shape, name, payload)
    if name in QUINARY or name in {ADAPTIVE_FORMAT, VECTOR_FORMAT}:
        from ..quantization.second_gen import encode_second_gen

        return encode_second_gen(values.shape, matrix, weights, name, scale=scale, ratio=ratio, learned=learned,
                                 global_scale=global_scale, method=method, device=device, ratio_group=ratio_group,
                                 vector_book=vector_book, profile=profile, mode_tile=mode_tile, complexity=complexity)
    width, group = HIERARCHICAL.get(name, (10, 10))
    search = solve_blocks
    if name == "mxt2-h2":
        from ..quantization.second_gen import solve_h2

        search = solve_h2
    table = MXT10 if name == "mxt-10" else scale_table(scale, learned)
    if name == "mxt-10":
        ratio = 1.0
    ratios = np.asarray(ratio, dtype=np.float64)
    if not np.isfinite(ratios).all() or (ratios < 1).any():
        raise ValueError("scale ratios must be finite and at least one")
    x = _blocks(matrix, width)
    w = _blocks(weights, width)
    if ratios.ndim:
        if ratios.shape != (rows,) or not np.isin(ratios, RATIOS).all():
            raise ValueError("per-channel ratios must use one supported ratio per row")
        if type(ratio_group) is not int or ratio_group < 1:
            raise ValueError("ratio group size must be a positive integer")
        grouped = ratios[::ratio_group]
        if not np.array_equal(np.repeat(grouped, ratio_group)[:rows], ratios):
            raise ValueError("each ratio group must share one ratio")
        prefix = np.searchsorted(np.sort(RATIOS), grouped).astype(np.uint8).tobytes()
        expanded = np.repeat(ratios, len(x) // rows)
        codes = np.empty(len(x), dtype=np.uint8)
        bits = np.empty((len(x), width // group), dtype=np.uint8)
        trits = np.empty(x.shape, dtype=np.int8)
        for chosen in np.unique(ratios):
            mask = expanded == chosen
            codes[mask], bits[mask], trits[mask] = search(
                x[mask], w[mask], table * global_scale, group, chosen, method=method, device=device)
    else:
        prefix = b""
        codes, bits, trits = search(x, w, table * global_scale, group, float(ratios),
                                          method=method, device=device)
    packed = pack_ternary(trits)
    if name in {"mxt-h2", "mxt2-h2"}:
        modifiers = np.packbits(bits, axis=1, bitorder="little")
        payload = np.column_stack((packed, codes, modifiers)).tobytes()
    elif name == "mxt-10":
        payload = packed.tobytes() + pack_bits(codes, 4)
    else:
        payload = packed.tobytes() + codes.tobytes() + pack_bits(bits, 1)
    codebook = tuple(table.tolist()) if scale == "learned" and name in HIERARCHICAL else ()
    return Encoded(values.shape, name, prefix + payload, scale,
                   float(ratios) if not ratios.ndim else 2.0, global_scale, bool(ratios.ndim), codebook,
                   ratio_group if ratios.ndim else 1)


def ratio_prefix(encoded, blocks, rows):
    if encoded.per_channel:
        if type(encoded.ratio_group) is not int or encoded.ratio_group < 1:
            raise ValueError("invalid ratio group size")
        groups = math.ceil(rows / encoded.ratio_group)
        indices = np.frombuffer(encoded.payload[:groups], dtype=np.uint8)
        table = np.sort(RATIOS)
        if len(indices) != groups or (indices >= len(table)).any():
            raise ValueError("invalid per-channel ratios")
        ratios = np.repeat(np.repeat(table[indices], encoded.ratio_group)[:rows], blocks // rows)[:, None]
        return groups, ratios
    return 0, encoded.ratio


def _hierarchical_fields(encoded, blocks, rows):
    name = encoded.format
    width, group = HIERARCHICAL.get(name, (10, 10))
    offset, ratios = ratio_prefix(encoded, blocks, rows)
    data = encoded.payload[offset:]
    packed_end = blocks * (width // 5)
    if name in {"mxt-h2", "mxt2-h2"}:
        payload = np.frombuffer(data, dtype=np.uint8).reshape(blocks, 10)
        packed, codes = payload[:, :8], payload[:, 8]
        bits = np.unpackbits(payload[:, 9:], axis=1, bitorder="little")
    else:
        packed = np.frombuffer(data[:packed_end], dtype=np.uint8).reshape(blocks, -1)
        if name == "mxt-10":
            codes = unpack_bits(data[packed_end:], 4, blocks)
            bits = np.zeros((blocks, 1), dtype=np.uint8)
        else:
            codes = np.frombuffer(data[packed_end:packed_end + blocks], dtype=np.uint8)
            bits = unpack_bits(data[packed_end + blocks:], 1, blocks * (width // group)).reshape(blocks, -1)
    return packed, codes, bits, ratios


def statistics(encoded):
    if encoded.format in {ADAPTIVE_FORMAT, VECTOR_FORMAT} or encoded.format in QUINARY:
        from .quinary import quinary_fields
        from .second_gen import adaptive_words, vector_fields

        rows, cols = _shape(encoded.shape)
        width = QUINARY.get(encoded.format, (40, 8))[0]
        count = rows * math.ceil(cols / width)
        offset, _ = ratio_prefix(encoded, count, rows)
        if encoded.format == ADAPTIVE_FORMAT:
            _, modes, _ = adaptive_words(encoded.payload[offset:], count)
            return {"mode_counts": np.bincount(modes, minlength=4).tolist()}
        if encoded.format == VECTOR_FORMAT:
            indices, scales = vector_fields(encoded.payload[offset:], count)
            return {"vector_counts": np.bincount(indices.ravel(), minlength=512).tolist(),
                    "scale_codes": np.bincount(scales, minlength=256).tolist()}
        digits, scales = quinary_fields(encoded, count, offset)
        return {"digit_counts": np.bincount(digits.ravel(), minlength=5).tolist(),
                "scale_codes": np.bincount(scales, minlength=1 << QUINARY[encoded.format][1]).tolist()}
    if encoded.format not in HIERARCHICAL and encoded.format != "mxt-10":
        return {}
    width = HIERARCHICAL.get(encoded.format, (10, 10))[0]
    rows, cols = _shape(encoded.shape)
    _, codes, bits, _ = _hierarchical_fields(encoded, rows * math.ceil(cols / width), rows)
    return {"scale_codes": np.bincount(codes, minlength=16 if encoded.format == "mxt-10" else 256).tolist(),
            "modifier_ones": int(bits.sum()), "modifier_count": bits.size}


def dequantize(encoded, *, dtype=np.float64):
    if encoded.format == "mxt-vector":
        from .vector_scalar import reconstruct

        return reconstruct(encoded).astype(dtype)
    if encoded.scalar is not None:
        from .scalar import reconstruct

        return reconstruct(encoded).astype(dtype)
    name, data = encoded.format, encoded.payload
    rows, cols = _shape(encoded.shape)
    if name == "bf16":
        return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(encoded.shape).astype(dtype)
    if name in {"mxfp8", "mxfp4", "nvfp4"}:
        width = 16 if name == "nvfp4" else 32
        blocks = rows * math.ceil(cols / width)
        codes = np.frombuffer(data[:blocks], dtype=np.uint8)
        factors = E4M3[codes] if name == "nvfp4" else decode_scales(codes, "e8m0")
        element_bits = 8 if name == "mxfp8" else 4
        elements = (np.frombuffer(data[blocks:], dtype=np.uint8) if element_bits == 8
                    else unpack_bits(data[blocks:], 4, blocks * width)).reshape(blocks, width)
        sign_bit = 1 << (element_bits - 1)
        levels = (E4M3 if name == "mxfp8" else E2M1)[elements & (sign_bit - 1)]
        decoded = np.where(elements & sign_bit, -levels, levels) * factors[:, None] * encoded.global_scale
    elif name in {"t158-absmean", "t158-opt"}:
        blocks = rows * math.ceil(cols / 160)
        scales = np.frombuffer(data[:4 * blocks], dtype="<f4")
        codes = np.frombuffer(data[4 * blocks:], dtype=np.uint8).reshape(blocks, 32)
        decoded = unpack_ternary(codes) * scales[:, None].astype(np.float64)
    elif name in QUINARY:
        decoded = reconstruct_quinary(encoded, rows, cols)
    elif name in {ADAPTIVE_FORMAT, VECTOR_FORMAT}:
        from .second_gen import reconstruct

        decoded = reconstruct(encoded, rows, cols)
    elif name in HIERARCHICAL or name == "mxt-10":
        width, group = HIERARCHICAL.get(name, (10, 10))
        blocks = rows * math.ceil(cols / width)
        packed, codes, bits, ratios = _hierarchical_fields(encoded, blocks, rows)
        scales = MXT10[codes] if name == "mxt-10" else decode_scales(codes, encoded.scale, encoded.learned)
        amplitudes = scales[:, None] * np.where(bits, ratios, 1) * encoded.global_scale
        trits = unpack_ternary(packed).reshape(blocks, -1, group)
        decoded = (trits * amplitudes[..., None]).reshape(blocks, width)
    else:
        raise ValueError(f"unknown format {name}")
    return decoded.reshape(rows, -1)[:, :cols].reshape(encoded.shape).astype(dtype)


def dequantize_torch(encoded, *, device="cuda", dtype=None):
    """Reference device reconstruction for the packed ternary microscaling codecs."""
    import torch

    name = encoded.format
    if name not in HIERARCHICAL and name != "mxt-10":
        raise ValueError("device reconstruction requires a ternary microscaling codec")
    rows, cols = _shape(encoded.shape)
    width, group = HIERARCHICAL.get(name, (10, 10))
    blocks = rows * math.ceil(cols / width)
    packed, codes, bits, ratios = _hierarchical_fields(encoded, blocks, rows)
    table = MXT10 if name == "mxt-10" else scale_table(encoded.scale, encoded.learned)
    if (packed > 242).any() or (codes >= len(table)).any():
        raise ValueError("invalid ternary byte or scale code")
    payload = torch.as_tensor(packed.astype(np.int16), device=device)
    powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=device)
    trits = (payload[..., None] // powers % 3 - 1).reshape(blocks, width)
    factors = torch.as_tensor(table[codes], dtype=torch.float64, device=device)[:, None]
    modifiers = torch.as_tensor(bits.astype(bool), device=device)
    ratios = torch.as_tensor(ratios, dtype=torch.float64, device=device)
    amplitudes = factors * torch.where(modifiers, ratios, 1) * encoded.global_scale
    decoded = trits * amplitudes.repeat_interleave(group, dim=1)
    return decoded.reshape(rows, -1)[:, :cols].reshape(encoded.shape).to(dtype or torch.float64)
