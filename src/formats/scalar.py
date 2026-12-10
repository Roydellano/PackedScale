"""Versioned microscaling payloads for independent scalar weight codes."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .packing import pack_pairs12, pack_words, unpack_pairs12, unpack_words
from .scales import scale_table

FAMILIES = {"mxi2": 4, "mxq-scalar": 5, "mx6": 6, "mx7": 7, "int3": 8}
PACKINGS = {"direct": None, "5x12": (5, 12), "3x7": (3, 7), "6x14": (6, 14),
            "3x8": (3, 8), "5x13": (5, 13), "10x29": (10, 29),
            "9x21": (9, 21), "12x28": (12, 28), "13x31": (13, 31),
            "2x6": (2, 6), "4x12": (4, 12), "5x15": (5, 15), "6x17": (6, 17),
            "8x23": (8, 23), "16x45": (16, 45)}


def radix_width(radix, digits):
    if radix < 2 or digits < 1:
        raise ValueError("radix and word dimensions must be positive")
    return (radix ** digits - 1).bit_length()


@dataclass(frozen=True)
class Layout:
    family: str
    group: int
    scale_bits: int = 8
    packing: str = "direct"
    scale: str = "e4m4"
    external: str = "tensor"

    def __post_init__(self):
        count = FAMILIES.get(self.family)
        if count is None or self.packing not in PACKINGS:
            raise ValueError("unknown scalar alphabet family or packing")
        if self.scale_bits not in (0, 4, 6, 8):
            raise ValueError("unsupported scalar scale width")
        if self.scale_bits:
            if type(self.group) is not int or self.group < 1 or self.group % self.word[0]:
                raise ValueError("scale group must contain complete weight words")
            if self.scale_bits < 8 and self.scale != "log-relative":
                raise ValueError("reduced-width scales require log-relative encoding")
            if self.scale_bits == 8 and self.scale == "log-relative":
                raise ValueError("log-relative encoding requires a four- or six-bit scale")
        elif self.group != 0 or self.external not in ("tensor", "channel") or self.packing != "direct":
            raise ValueError("external-only scaling uses direct packing without local groups")
        if self.external not in ("tensor", "channel") or (self.scale_bits and self.external != "tensor"):
            raise ValueError("invalid normalization scope for this layout")
        if radix_width(count, self.word[0]) > self.word[1]:
            raise ValueError("packed word cannot represent this alphabet")

    @property
    def word(self):
        return PACKINGS[self.packing] or (1, (FAMILIES[self.family] - 1).bit_length())

    @property
    def nominal_bpw(self):
        width, bits = self.word
        return bits / width + (self.scale_bits / self.group if self.group else 0.)


def scale_grid(layout, learned=None):
    if layout.scale != "log-relative":
        return scale_table(layout.scale, learned)
    levels = 1 << layout.scale_bits
    step = {4: .4, 6: .125}[layout.scale_bits]
    return np.r_[0., np.exp2((np.arange(1, levels) - levels // 2) * step)]


def alphabet_bytes(levels, kind=None):
    levels = np.atleast_2d(levels)
    if kind is None:
        kind = "i1" if np.all(levels == np.round(levels)) and np.max(np.abs(levels)) <= 127 else "f2"
    if kind not in ("i1", "f2", "f4"):
        raise ValueError("invalid scalar dictionary dtype")
    if kind == "i1" and (np.any(levels != np.round(levels)) or np.max(np.abs(levels)) > 127):
        raise ValueError("integer book requires signed integer levels in [-127,127]")
    return levels.astype(np.dtype("<" + kind)).tobytes(), kind


def _books(data, kind, count):
    if kind not in ("i1", "f2", "f4"):
        raise ValueError("invalid scalar dictionary dtype")
    a = np.frombuffer(data, dtype="<" + kind).astype(np.float64)
    if not len(a) or len(a) % count:
        raise ValueError("invalid scalar dictionary length")
    a = a.reshape(-1, count)
    if not np.isfinite(a).all() or np.any(np.diff(a, axis=1) <= 0) or (a[:, 0] >= 0).any() or (a[:, -1] <= 0).any():
        raise ValueError("scalar alphabet must be signed, finite and strictly increasing")
    return a


def _pack(values, bits):
    if not 1 <= bits <= 64 or np.any(values < 0) or (bits < 64 and np.any(values >= 1 << bits)):
        raise ValueError("invalid scalar word")
    if bits == 8:
        return values.astype(np.uint8).tobytes()
    if bits in (2, 4):
        lane = 8 // bits
        padded = np.pad(values, (0, -len(values) % lane)).reshape(-1, lane)
        return (padded @ (1 << np.arange(0, 8, bits, dtype=np.uint8))).astype(np.uint8).tobytes()
    if bits == 12:
        paired = np.pad(values, (0, len(values) % 2))
        return pack_pairs12(paired).tobytes()[:(len(values) * 12 + 7) // 8]
    if bits <= 16:
        return pack_words(values, bits).tobytes()
    word_type = np.uint64 if bits > 32 else np.uint32
    return np.packbits((values.astype(word_type)[:, None] >> np.arange(bits, dtype=word_type)) & 1,
                       bitorder="little").tobytes()


def _unpack(data, bits, length):
    expected = (bits * length + 7) // 8
    if len(data) != expected or (bits * length % 8 and data[-1] >> (bits * length % 8)):
        raise ValueError("invalid scalar bit stream length or padding")
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 8:
        return raw
    if bits in (2, 4):
        shifts = np.arange(0, 8, bits, dtype=np.uint8)
        return ((raw[:, None] >> shifts) & ((1 << bits) - 1)).ravel()[:length]
    if bits == 12:
        if length % 2:
            raw = np.r_[raw, np.uint8(0)]
        return unpack_pairs12(raw)[:length]
    if bits <= 16:
        return unpack_words(data, bits, length)
    unpacked = np.unpackbits(raw, bitorder="little")[:length * bits].reshape(length, bits)
    word_type = np.uint64 if bits > 32 else np.uint32
    return unpacked @ (word_type(1) << np.arange(bits, dtype=word_type))


def pack_digits(digits, layout):
    count, bits = layout.word
    radix = FAMILIES[layout.family]
    digits = np.asarray(digits)
    if digits.dtype.kind not in "ui" or digits.size % count or np.any(digits < 0) or np.any(digits >= radix):
        raise ValueError("invalid scalar digits")
    if count > 1:
        word_type = np.uint64 if bits > 32 else np.uint32
        digits = digits.reshape(-1, count) @ (radix ** np.arange(count, dtype=word_type))
    return _pack(digits.ravel(), bits)


def unpack_digits(payload, length, layout):
    count, bits = layout.word
    radix = FAMILIES[layout.family]
    if length % count:
        raise ValueError("expected complete scalar words")
    words = _unpack(payload, bits, length // count)
    if np.any(words >= radix ** count):
        raise ValueError("invalid scalar word")
    if count == 1:
        return words
    word_type = np.uint64 if bits > 32 else np.uint32
    return (words[:, None] // (radix ** np.arange(count, dtype=word_type)) % radix).astype(np.uint8).ravel()


def encode(matrix, layout, levels, *, importance=None, normalization=1., learned=None, book_group=0,
           kind=None, method="fast", device="cpu"):
    """Return an MXW1 tensor part, using only serialized coefficients for search."""
    from .codec import Encoded
    from ..quantization.scalar import solve

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("expected a finite, nonempty scalar matrix")
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("normalization must be positive and finite")
    rows, cols = matrix.shape
    weights = np.broadcast_to(1. if importance is None else np.asarray(importance, dtype=np.float32), matrix.shape)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid diagonal importance")
    book_data, kind = alphabet_bytes(levels, kind)
    books = _books(book_data, kind, FAMILIES[layout.family])
    if type(book_group) is not int or book_group < 0 or len(books) != (math.ceil(rows / book_group) if book_group else 1):
        raise ValueError("invalid scalar dictionary scope")
    scale_table_data = scale_grid(layout, learned) * normalization if layout.scale_bits else None
    width = layout.group or cols
    pad = -cols % width
    x = np.pad(matrix, ((0, 0), (0, pad))).reshape(-1, width)
    w = np.pad(weights, ((0, 0), (0, pad))).reshape(-1, width)
    blocks_per_row = math.ceil(cols / width)
    blocks_per_book = (book_group or rows) * blocks_per_row
    scale_codes = np.empty(len(x), dtype=np.uint8 if layout.scale_bits else "<f4")
    digits = np.empty(x.shape, dtype=np.uint8)
    for i, book in enumerate(books):
        region = slice(i * blocks_per_book, (i + 1) * blocks_per_book)
        table = [normalization] if not layout.scale_bits and layout.external == "tensor" else scale_table_data
        if isinstance(table, list):
            _, digits[region] = solve(x[region], w[region], book, np.array(table), device=device, method="exact")
        else:
            scale_codes[region], digits[region] = solve(x[region], w[region], book, table, method=method, device=device)
    if layout.scale_bits:
        body = _pack(scale_codes, layout.scale_bits)
    elif layout.external == "channel":
        body = scale_codes.tobytes()
    else:
        body = b""
    body += pack_digits(digits, layout)
    metadata = {**asdict(layout), "book_group": book_group, "book_dtype": kind}
    return Encoded(matrix.shape, layout.family, body, scale=layout.scale, global_scale=float(normalization),
                   learned=tuple(np.asarray(learned, dtype="<f4")) if layout.scale == "learned" else (),
                   scalar=metadata, alphabet=book_data)


def fields(encoded):
    layout = Layout(**{key: encoded.scalar[key] for key in Layout.__dataclass_fields__})
    rows, cols = encoded.shape
    if encoded.format != layout.family or min(rows, cols) < 1 or not np.isfinite(encoded.global_scale) or encoded.global_scale <= 0:
        raise ValueError("invalid scalar weight metadata")
    group = encoded.scalar["book_group"]
    books = _books(encoded.alphabet, encoded.scalar["book_dtype"], FAMILIES[layout.family])
    if type(group) is not int or group < 0 or len(books) != (math.ceil(rows / group) if group else 1):
        raise ValueError("invalid scalar row group")
    width = layout.group or cols
    blocks_per_row = math.ceil(cols / width)
    count = rows * blocks_per_row
    if layout.scale_bits:
        offset = (count * layout.scale_bits + 7) // 8
        codes = _unpack(encoded.payload[:offset], layout.scale_bits, count)
        grid = scale_grid(layout, encoded.learned)
        if (codes >= len(grid)).any():
            raise ValueError("invalid scalar scale code")
        scales = grid[codes] * encoded.global_scale
    elif layout.external == "channel":
        offset = 4 * rows
        scales = np.frombuffer(encoded.payload[:offset], dtype="<f4")
        if len(scales) != rows or not np.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("invalid channel normalization")
        codes = None
    else:
        offset = 0
        scales = np.full(rows, encoded.global_scale)
        codes = None
    digits = unpack_digits(encoded.payload[offset:], count * width, layout).reshape(count, width)
    return layout, books, group, scales, digits, codes


def reconstruct(encoded):
    _, books, group, scales, digits, _ = fields(encoded)
    rows, cols = encoded.shape
    if group:
        by_row = books[np.arange(rows) // group]
        block_books = np.repeat(by_row, len(scales) // rows, axis=0)
        values = np.take_along_axis(block_books, digits, axis=1)
    else:
        values = books[0][digits]
    return (values * scales[:, None]).reshape(rows, -1)[:, :cols]


def _slice_words(stream, offset, bits, count):
    first_byte, shift = divmod(offset * bits, 8)
    size = count * bits
    raw = stream[first_byte:first_byte + (shift + size + 7) // 8]
    if len(raw) != (shift + size + 7) // 8:
        raise ValueError("truncated scalar block")
    # At most one block is extracted, even when its first word is unaligned.
    value = (int.from_bytes(raw, "little") >> shift) & ((1 << size) - 1)
    return value.to_bytes((size + 7) // 8, "little")


def decode_block(encoded, row, block):
    """Decode a single weight group using arithmetic offsets into its part."""
    layout = Layout(**{key: encoded.scalar[key] for key in Layout.__dataclass_fields__})
    rows, cols = encoded.shape
    width = layout.group or cols
    per_row = math.ceil(cols / width)
    if not 0 <= row < rows or not 0 <= block < per_row:
        raise IndexError("scalar block outside the tensor")
    index = row * per_row + block
    if layout.scale_bits:
        prefix = (rows * per_row * layout.scale_bits + 7) // 8
        scale_bits = _slice_words(encoded.payload, index, layout.scale_bits, 1)
        grid = scale_grid(layout, encoded.learned)
        code = scale_bits[0]
        if code >= len(grid):
            raise ValueError("invalid scalar scale code")
        scale = grid[code] * encoded.global_scale
    elif layout.external == "channel":
        prefix = rows * 4
        scale = np.frombuffer(encoded.payload, dtype="<f4", count=1, offset=row * 4)[0]
    else:
        prefix = 0
        scale = encoded.global_scale
    entries, bits = layout.word
    # Slice the payload through a memoryview so random access never copies the remaining tensor.
    data = _slice_words(memoryview(encoded.payload)[prefix:], index * width // entries, bits, width // entries)
    digits = unpack_digits(data, width, layout)
    group = encoded.scalar["book_group"]
    dictionary = _books(encoded.alphabet, encoded.scalar["book_dtype"], FAMILIES[layout.family])
    values = dictionary[row // group if group else 0, digits] * scale
    return values[:min(width, cols - block * width)]
