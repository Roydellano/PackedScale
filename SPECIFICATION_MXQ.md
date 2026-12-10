# MXQ reference formats

## V0.7.1 scalar extension

Archives with family `mxq-scalar` use the [V0.7.1 scalar part layout](SPECIFICATION_MXI2.md#scalar-part-layout). The symmetric alphabet is `{-R,-1,0,+1,+R}`. Learned and asymmetric dictionaries store any five ascending signed levels. Earlier `mxq-*` archives retain their layout below.

| Packing | Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|---:|
| 5×12 | 160 | 384 | 8 | 2.4500 |
| 5×12 | 80 | 192 | 8 | 2.5000 |
| 5×12 | 40 | 96 | 8 | 2.6000 |
| 5×12 | 20 | 48 | 8 | 2.8000 |
| 5×12 | 10 | 24 | 8 | 3.2000 |
| 3×7 | 39 | 91 | 8 | 2.5385 |
| 3×7 | 45 | 105 | 8 | 2.5111 |
| 6×14 | 36 | 84 | 8 | 2.5556 |
| 6×14 | 24 | 56 | 6 | 2.5833 |

The first weight is the least significant radix-5 digit. The maxima for 3×7, 5×12, and 6×14 are 124, 3,124, and 15,624 respectively. The dense streams can cross byte and group boundaries. The 92-bit 36-weight block uses 84 weight bits in one stream and eight scale bits in the other. Padding is applied per row in weights and at the end of each stream in bits.

V0.7.3 also accepts 9×21, 12×28 and 13×31 words. Each word stores the same radix-5 integer and rejects values at or above the corresponding power of five. An independent scale group must have a whole number of words. A six-weight word can be split into two three-weight lookup indices using radix 125. The six-weight variants with four-bit scales at G12, G18 and G24 use 2.6667, 2.5556 and 2.5000 nominal BPW. Six-bit scales at G24, G30 and G36 use 2.5833, 2.5333 and 2.5000 nominal BPW. See the [packing and quality comparisons](results/V0.7.3.md).

## V0.6 formats

MXQ stores a five-level symmetric weight alphabet. A block has a shared scale `S`, shared ratio `R`, and optional external normalization `G`. Digit 0 through 4 maps respectively to `-R, -1, 0, 1, R`. Reconstructed weights use `G * S * coefficient`. Digit 2 is the canonical zero, including at the end of a padded row and throughout a block stored with scale zero.

## Base-5 layout

For five successive digits `d[0..4]`, store the unsigned word `sum(d[i] * 5^i)`. Words 0 through 3124 are valid. A decoder rejects words 3125 through 4095. Words are packed little-endian from bit 0. For two consecutive 12-bit words `a,b`, the three bytes are `a & 255`, `(a >> 8) | ((b & 15) << 4)`, and `b >> 4`.

| Identifier | Weights per block | Digit words | Scale | Body |
| --- | ---: | ---: | --- | ---: |
| `mxq-2.4` | 10 | 2 | External tensor value `G`, `S=1` | 24 bits |
| `mxq-2.5` | 80 | 16 | Final byte, named 8-bit scale table | 200 bits |
| `mxq-2.6` | 40 | 8 | Final byte, named 8-bit scale table | 104 bits |
| `mxq-2.7` | 40 | 8 | Ninth 12-bit word, `S=2^((code-3072)/128)` | 108 bits |

For MXQ-2.7 the scale code ranges from 0 through 4095. Consecutive records share a byte boundary for alternate blocks. Any unused bits after the last block are zero. Each tensor panel flattens trailing dimensions and pads each row in isolation. Given row `r` and block `j`, calculate `index=r*ceil(cols/width)+j`. The bit position is `8*prefix_bytes + index*body_bits`. A reader finds the panel through the manifest, reads that panel's ratio header and uses the containing byte and its bit offset. All byte-aligned MXQ-2.6 blocks use 13 bytes.

MXQ uses the same MXW1 container and grouped ratio prefix as [MXT2](SPECIFICATION_MXT2.md). External `G`, ratio bytes, tensor headers, retained raw weights, tokenizer assets, and row alignment all contribute to effective archive BPW. A non-power-of-two ratio or non-integer global normalization can require general scale arithmetic at inference. Base-5 arithmetic and a decode LUT are both possible; the Python reference uses a LUT and measured GPU kernel performance remains open.

## Numerical H2.8 conversion

For each H2.8 weight with ternary digit `T` and binary modifier `b`, the MXQ digit is `2 + T*(1+b)`. Copy the source scale byte, ratio metadata and global normalization unchanged. Redundant encodings for zero become digit 2. Copy retained raw tensors and model assets in source order. Compare reconstructed arrays after packet serialization and reject any numerical mismatch. The original ternary-plus-modifier bit patterns are recoverable for nonzero values only.
