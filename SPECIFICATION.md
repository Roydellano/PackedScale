# MXT-H2 reference specification

## Superblock

Each 40-weight superblock stores the following 10 bytes, in order.

| Byte | Encoding |
|---|---|
| 0–7 | Each byte contains five ternary values. The first value is the least significant base-3 digit. Digits 0, 1, and 2 represent −1, 0, and +1. |
| 8 | Base-scale table index. |
| 9 | Eight group modifiers. Bit 0 describes byte 0. |

Decoded value `j` in group `i` is `G × S × ratio**modifier[i] × ternary[i,j]`. `G` defaults to 1 and the default ratio is 2. Invalid ternary bytes 243–255 and invalid scale codes raise `ValueError`. A zero block uses packed digits all equal to 1, the lowest scale code, and all modifier bits clear.

Blocks are contiguous along the innermost tensor dimension. The final block of each row is padded with ternary zeros and ignored by the objective. The stored shape removes that padding on decode. The raw superblock payload is 2.00 BPW for a block-aligned tensor. The stats report serialized BPW separately and include headers, row padding, codebook, and ratio metadata as applicable.

## Scale representations

| Table | Encoding | Zero and range |
|---|---|---|
| E8M0 | Exponent bias 127, no mantissa or subnormals. Code 255 is reserved. | No exact zero. `2^-127` to `2^127`. |
| Unsigned E5M3 | Bias 15. Exponent 0 uses `fraction × 2^(1-bias)`. Other exponents use `(1+fraction) × 2^(exponent-bias)`. | Code 0 is zero. `2^-17` to 122880 for positive values. |
| Unsigned E4M4 | Bias 7 and the same exponent treatment as unsigned E5M3. | Code 0 is zero. `2^-10` to 496 for positive values. |
| Log8 | `2^((code-192)/8)`. | No exact zero. `2^-24` to `2^(63/8)`. |
| Learned | 256 nondecreasing positive values stored as little-endian FP32. The benchmark initializes them from train-block RMS quantiles in log space. | Range from the first entry to the last. |

Both custom unsigned floating formats treat the all-ones exponent as finite. The nearest-code API saturates at either endpoint and resolves a midpoint to the lower code. The quantizer searches serialized codes directly. It can use a tensor-wide ratio or one byte per output channel indexing the sorted ratio set. A grouped ratio option stores one index per contiguous group of rows and a `ratio_group` field in the existing tensor header. A header without that field means one index per row. The 10-byte block layout is unchanged.

## Search

The reference accepts finite FP32 weights and nonnegative activation importance. For a fixed scale and group modifier, the closest ternary weight is zero unless `2 × abs(weight)` exceeds the group amplitude. The improvement from choosing a nonzero assignment is `importance × max(0, amplitude × (2 × abs(weight) − amplitude))`. The quantizer sums these improvements, takes the better modifier per group, then takes the best base code. Exact search covers the entire valid table. FP64 score accumulation and per-block normalization support the FP32 dynamic range. Ties prefer zero trits, modifier 0, and the lowest scale code in search order. CPU and CUDA use the same candidates and arithmetic objective.

Fast search scores serialized neighbors of a short list of fractions of the maximum block magnitude. It retains scale code 0 as a candidate. It can miss the exact optimum. Its audit compares both searches on the same held-out weights.

`dequantize_torch` assembles the ternary microscaling weights on a PyTorch device. Both reference decoders materialize the reconstructed tensor.

## Tensor container and other codecs

`MXW1` starts with four magic bytes and a little-endian UINT32 length for a UTF-8 JSON header. The header records the format, true shape, and decoding metadata. The learned scale table follows the header when used. Optional channel ratio indices precede the weight payload. The model archive concatenates tensor panels and indexes their offsets and lengths in `manifest.json`. It includes checkpoint configuration and tokenizer assets.

Hierarchical variants outside MXT-H2 write densely packed base-3 bytes for all blocks first, followed by one base-scale byte per block and a contiguous little-endian modifier bitstream. They pad the modifier stream once, at its end. `mxt-10` stores two base-3 bytes and one UINT4 log-scale index per ten weights. Its tensor multiplier is the absolute maximum. The two T1.58 references use one FP32 scale per 160 weights with either AbsMean or an optimized ternary threshold. This is a weight-only PTQ comparison using BitNet-style ternary weights. MXFP4 and MXFP8 use 32-weight OCP reference blocks and E8M0 shared scales. NVFP4 uses 16-weight E2M1 blocks and E4M3 shared scales with FP32 tensor normalization. These are scalar numerical references for the weight layouts.

- [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [NVIDIA NVFP4 format](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- [BitNet b1.58 paper](https://arxiv.org/abs/2402.17764)
- [Ternary Weight Networks](https://arxiv.org/abs/1605.04711)
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)
- [GPTQ weight reconstruction and error compensation](https://arxiv.org/abs/2210.17323)
- [Bitnet.cpp packed inference](https://arxiv.org/abs/2502.11880)

## Extended MXW1 layouts

- [MXT2 and vector dictionaries](SPECIFICATION_MXT2.md)
- [MXI2 scalar container](SPECIFICATION_MXI2.md)
- [MXQ quinary packing and scaling](SPECIFICATION_MXQ.md)
- [MX6 senary packing and scaling](SPECIFICATION_MX6.md)
- [MX7 septenary packing and INT3](SPECIFICATION_MX7.md)
- [MX-DA adaptive precision archive](SPECIFICATION_MXDA.md)
