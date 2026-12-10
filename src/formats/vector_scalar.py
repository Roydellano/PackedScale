"""Fixed-width vector microscaling with flat, additive, or product dictionaries."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .scalar import _pack, _unpack
from .scales import scale_table

FORMAT = "mxt-vector"


@dataclass(frozen=True)
class VectorLayout:
    dimension: int
    group: int
    widths: tuple
    mode: str = "flat"
    scale_bits: int = 8
    dtype: str = "f2"

    def __post_init__(self):
        if self.dimension < 2 or self.group < 1 or self.group % self.dimension:
            raise ValueError("scale groups must contain complete vectors")
        if not self.widths or any(type(b) is not int or not 1 <= b <= 15 for b in self.widths):
            raise ValueError("index widths must be 1 through 15")
        if self.mode not in ("flat", "product", "additive") or (self.mode == "flat") != (len(self.widths) == 1):
            raise ValueError("invalid vector dictionary mode")
        if self.mode == "product" and self.dimension % len(self.widths):
            raise ValueError("product dictionaries require equal-size coordinate partitions")
        if self.scale_bits not in (4, 6, 8) or self.dtype not in ("i1", "f2"):
            raise ValueError("unsupported vector scale or coefficient width")

    @property
    def part_dimension(self):
        return self.dimension // len(self.widths) if self.mode == "product" else self.dimension

    @property
    def nominal_bpw(self):
        return sum(self.widths) / self.dimension + self.scale_bits / self.group


def book_bytes(layout, books):
    if len(books) != len(layout.widths):
        raise ValueError("incorrect number of vector books")
    storage = []
    for width, book in zip(layout.widths, books, strict=True):
        values = np.asarray(book)
        if values.shape != (1 << width, layout.part_dimension) or not np.isfinite(values).all():
            raise ValueError("invalid vector dictionary")
        if layout.dtype == "i1":
            values = np.clip(np.rint(values * 16), -127, 127)
        storage.append(values.astype("<" + layout.dtype).tobytes())
    return b"".join(storage)


def read_books(layout, blob):
    values = np.frombuffer(blob, dtype="<" + layout.dtype)
    lengths = np.array([1 << b for b in layout.widths]) * layout.part_dimension
    if len(values) != lengths.sum():
        raise ValueError("invalid serialized vector dictionary size")
    values = values.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite vector coefficients")
    if layout.dtype == "i1":
        values /= 16.
    return [b.reshape(-1, layout.part_dimension) for b in np.split(values, np.cumsum(lengths)[:-1])]


def grid_for(layout):
    if layout.scale_bits == 8:
        return scale_table("e4m4")
    step = .4 if layout.scale_bits == 4 else .125
    count = 1 << layout.scale_bits
    return np.r_[0., 2. ** ((np.arange(1, count) - count // 2) * step)]


def fields(packet):
    options = {**packet.scalar, "widths": tuple(packet.scalar["widths"])}
    layout = VectorLayout(**options)
    if packet.format != FORMAT or len(packet.shape) != 2 or min(packet.shape) < 1:
        raise ValueError("invalid vector packet")
    if not np.isfinite(packet.global_scale) or packet.global_scale <= 0:
        raise ValueError("invalid vector normalization")
    rows, columns = packet.shape
    groups = rows * math.ceil(columns / layout.group)
    count = groups * layout.group // layout.dimension
    books = read_books(layout, packet.alphabet)
    offset = (groups * layout.scale_bits + 7) // 8
    codes = _unpack(packet.payload[:offset], layout.scale_bits, groups)
    scales = grid_for(layout)[codes] * packet.global_scale
    indices = []
    for width in layout.widths:
        end = offset + (count * width + 7) // 8
        indices.append(_unpack(packet.payload[offset:end], width, count))
        offset = end
    if len(packet.payload) != offset:
        raise ValueError("invalid vector packet length")
    return layout, scales, indices, books


def reconstruct(packet):
    layout, scales, indices, books = fields(packet)
    vectors = [book[index] for book, index in zip(books, indices, strict=True)]
    if layout.mode == "product":
        values = np.concatenate(vectors, axis=-1)
    else:
        values = sum(vectors)
    rows, columns = packet.shape
    return (values.reshape(-1, layout.group) * scales[:, None]).reshape(rows, -1)[:, :columns]


def encode(matrix, layout, books, *, importance=None, normalization=1., method="fast", device="cpu"):
    from .codec import Encoded
    from ..quantization.vector_scalar import quantize_vectors

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("expected a finite, nonempty weight matrix")
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("invalid vector normalization")
    weights = np.broadcast_to(1. if importance is None else np.asarray(importance), matrix.shape)
    if (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError("invalid vector importance")
    blob = book_bytes(layout, books)
    pad = -matrix.shape[1] % layout.group
    x, w = [np.pad(a, ((0, 0), (0, pad))).reshape(-1, layout.group) for a in (matrix, weights)]
    codes, indices = quantize_vectors(x, w, layout, read_books(layout, blob), grid_for(layout) * normalization,
                                      device=device, method=method)
    body = _pack(codes, layout.scale_bits)
    body += b"".join(_pack(index, width) for index, width in zip(indices, layout.widths, strict=True))
    return Encoded(matrix.shape, FORMAT, body, global_scale=normalization, scalar=asdict(layout), alphabet=blob)
