# MXI2 and the V0.7.1 scalar container

MXI2 stores two bits per weight. Codes 00, 01, 10 and 11 select the ordered coefficients `{-R,-1,+1,+R}`. A weight reconstructs as `G × S × Q`. Asymmetric and learned alphabets use the same codes in increasing numerical order. Zero is representable when a dictionary coefficient or the local scale equals zero.

| Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---:|---:|---:|---:|
| 128 | 256 | 8 | 2.0625 |
| 64 | 128 | 8 | 2.125 |
| 40 | 80 | 8 | 2.200 |
| 32 | 64 | 8 | 2.250 |
| 20 | 40 | 8 | 2.400 |
| 16 | 32 | 8 | 2.500 |
| 10 | 20 | 8 | 2.800 |
| 8 | 16 | 8 | 3.000 |

Four- and six-bit scales directly replace eight-bit scale codes. Both external-only controls store two weight bits per position before end-of-stream padding. The tensor-level control uses MXW1 global normalization `G` and omits the scale stream. The channel-level control applies one little-endian nonnegative FP32 scale per row from the scale stream.

## Scalar part layout

The common layout applies to MXI2, [MX6](SPECIFICATION_MX6.md), [MX7](SPECIFICATION_MX7.md), V0.7.1 quinary and INT3. A standalone part starts with ASCII `MXW1` and a little-endian unsigned 32-bit JSON-header length. The UTF-8 header includes the original two-dimensional part shape, format, `global_scale` and a `scalar` object. Its fields are `family`, `group`, `scale_bits`, `packing`, `scale`, `external`, `book_group` and `book_dtype`. The optional `codebook_bytes` field declares a 1,024-byte scale table of 256 increasing little-endian FP32 entries directly after the header. The optional `alphabet_bytes` field declares the weight dictionary length directly after any scale table.

The weight dictionary contains ascending signed coefficients in little-endian INT8, FP16, or FP32, identified by `i1`, `f2`, or `f4`. One dictionary covers the part when `book_group=0`. Otherwise, consecutive groups of output rows take consecutive dictionaries. Each dictionary holds four, five, six, seven, or eight coefficients according to its family. Learned dictionaries normalize the largest magnitude to one before rounding to FP16. The encoder uses stored coefficients for assignment and scale search.

The body has two consecutive streams.

1. Local scale codes of 4, 6, or 8 bits in row-major block order, or FP32 output-row scales for the channel-only control.
2. Weight words in row-major block order. For radix `N`, a word has value `Σ d[j] × N^j`. Direct codes represent a single digit. Word width follows the packing field. Codes at or above `N^digits_per_word` are reserved.

Both streams begin at the low bit of their first byte and may cross byte boundaries. Each stream ends with zero high padding. Rows pad to a whole local scale group. Padded weights contribute zero importance during scale search and the decoder trims them. Given `B=ceil(columns/group)`, row `r` and group `b` have block index `r × B + b`. The scale and weight bit offsets follow from fixed widths. External-only scaling uses contiguous direct digits with no row alignment. The reference rejects truncated streams, reserved weight words and nonzero high padding.

The archive manifest locates parts inside `weights.bin`. An archive part can omit the inline dictionary and use the tensor's `scalar_table` byte range into `scalar-codebooks.bin`. The writer deduplicates identical dictionaries across tensors. Archive BPW counts the sidecar, manifest, asset files, row tails, stream ends, part headers, local-scale dictionaries, and higher-precision tensors.

## Scale encodings

Eight-bit scales reuse E8M0, E4M4, E5M3, Log8, or learned values. E8M0 reserves code 255. See the [existing scale tables](src/formats/scales.py).

For the reduced-width logarithmic scales, code zero represents zero. Code `c > 0` represents `2^((c−2^(bits−1)) × step)` before multiplying by `G`. The step is 0.4 for four bits and 0.125 for six. To determine `G`, divide the fitting rows’ activation-weighted RMS by the dictionary RMS.

## Reference accumulation

For symmetric MXI2 code `d`, sign is `2 × (d >> 1) − 1`. The outer-magnitude flag is `1 XOR ((d XOR (d >> 1)) AND 1)`. Signed unit and outer sums `A` and `B` give `G × S × (A + R × B)`. Power-of-two ratios allow an integer shift under a common INT8 activation scale. BF16 activations can accumulate and combine the partial sums in FP32.
