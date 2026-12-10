# MXT2 reference formats

The format identifiers are `mxt2-h2`, `mxt2-da2`, and `mxt2-h2-cb`. Every superblock contains 40 weights in 10 bytes. The payload density is 2.00 bits per weight before metadata and row padding. The original `mxt-h2` identifier and layout in [SPECIFICATION.md](SPECIFICATION.md) remain readable.

## Tensor layout and archive

Flatten trailing tensor dimensions into columns and traverse rows in tensor order. Superblocks stay within rows. Encode padding columns as numerical zero and discard them on reconstruction. A byte-aligned superblock at row `r` and in-row index `j` begins at `prefix_bytes + 10 * (r * ceil(cols/40) + j)`. The optional prefix stores a one-byte ratio index per contiguous group of output rows using the ordered ratio table in [SPECIFICATION.md](SPECIFICATION.md). Without the prefix, the MXW1 header provides the tensor ratio. The header also provides the external scalar `G`, default 1.

The MXW1 container starts with ASCII `MXW1`, a little-endian 32-bit JSON header length, and the UTF-8 header. Optional learned scale data uses 256 little-endian FP32 entries after the header. An inline vector dictionary, if present, follows the scale data. The ratio prefix and superblocks follow. In a model archive, a manifest entry can point to a dictionary in `codebooks.bin` by byte offset and length. The exporter writes each distinct dictionary once, and references its stored bytes for every panel in the tensor. Archive BPW includes all manifest, tokenizer, raw tensor, ratio, dictionary, panel header, and padding bytes.

## MXT2-H2

Bytes 0–7 are eight base-3 groups. In each byte the five digits are `T+1`, least significant digit first. Valid packed bytes range 0–242. Byte 8 is the shared 8-bit scale index and byte 9 contains modifiers in group order, beginning at bit 0. Reconstruction for weight `j` in group `i` is `G * S * R^b[i] * T[i,j]`. The body is identical to the first-generation H2 body. An old reader can decode its body under the original identifier given the same header scale and ratio metadata.

The exact quantizer searches the serialized scale table, each group's modifier and the corresponding trit assignments under a diagonal objective. The fast solver proposes serialized scales, selects under the same weighted loss and performs iterative scale refinement with scale, modifier and trit reassignment. The optional blockwise covariance solver preserves the same payload.

## MXT2-DA2

Bytes 0–7 store the same base-3 groups as MXT2-H2. Read bytes 8–9 as a little-endian unsigned 16-bit word. Its low two bits store the mode. The remaining 14 bits form `u = word >> 2`. The four modes are defined below. Within any field list, position 0 is the first group in increasing column order.

| Mode | Consecutive groups | Scale payload and decoding |
| --- | ---: | --- |
| 00 | 1 × 40 | Code `u` from 0 to 16,383. Scale `2^((u-12288)/512)`. |
| 01 | 2 × 20 | Codes `(u >> (7*i)) & 127`. Each scale is `2^((code-96)/8)`. |
| 10 | 4 × 10 | Shared `selector=u & 3`. Codes `(u >> (2+3*i)) & 7`. The reference palette is `2^(-10 + 2*selector + code)`. The alternate `local` palette is `2^(-11 + 1.5*selector + 0.75*code)`. |
| 11 | 8 × 5 | Code `u & 63`. Shared scale is `2^((code-48)/4)`. Bit `6+i` selects `R*S` for group `i`, with clear bit selecting `S`. |

Scales are strictly positive. The ranges of mode 00, mode 01, and mode 11 are respectively `[2^-24, 2^(4095/512)]`, `[2^-12, 2^(31/8)]` and `[2^-12, 2^(15/4)]`. The reference palette spans `[2^-10, 2^3]` and the local palette spans `[2^-11, 2^-1.25]`. All modes multiply decoded scales by `G`, then by the trit. The optional MXW1 `profile` field selects the palette and defaults to `reference`. Both palettes have the same block width and location formula.

The alternate `split` profile changes the mode 01 allocation. Keep two 7-bit fields. The low six bits of each field decode through the mode 11 scale table. The high bit optionally multiplies the second 10 weights in that 20-weight half by `R`. The first 10 weights use the base directly. The mode covers four logical groups of ten with two independent bases and two modifiers. Other mode encodings match the reference profile.

The quantizer scores all four modes. Tile selection can force one mode across consecutive superblocks in a row. An optional penalty uses effective group counts `1,2,4,8` as a proxy for decoder complexity and scales the penalty by the block's importance-weighted energy. Tile size and penalty alter selection only. The explicit mode in each superblock is sufficient to decode either experiment.

## MXT2-H2-CB

Bytes 0–8 contain eight unsigned 9-bit indices as a little-endian bitstream. The first index starts at bit 0 and index `i` starts at bit `9*i`. Byte 9 is an index into the chosen 8-bit scale table. Index `k` selects five consecutive coefficients at row `k` of a 512 × 5 dictionary. Archive entries use one dictionary for the whole tensor. A model-level or projection-family dictionary can be shared across multiple tensors.

The integer dictionary is 2,560 bytes of signed 8-bit symbols in `{-2,-1,0,1,2}`. Interpret the endpoint symbols as `-R` and `+R`. All coefficients in a block use the same factor `G*S`. The optional float control is 5,120 bytes of finite little-endian FP16 coefficients, interpreted literally. Every dictionary includes a numerical zero vector. The legacy dictionary contains all 485 H2 vectors and 27 additional mixed-magnitude vectors. With identical ratio and scale settings, its exhaustive search attains an error no larger than H2's. Fast shortlist search is approximate.

One superblock requires eight dictionary lookups and one shared scale decode. For an integer dictionary with `R=2` the signed coefficients can use shifts and sign operations in an integer accumulation experiment. Codebook bytes fit in a small device cache or shared-memory allocation, but lookup locality, warp behavior, register use and general ratios need direct measurement. Ten-byte records cross some vector-load boundaries. Neither the body widths nor the expected lookup counts provide a measured GEMV speedup.

## V0.7.2 vector experiment

The separate MXW1 part format `mxt-vector` stores `dimension`, scale `group`, subdictionary `widths`, `mode`, `scale_bits`, and coefficient `dtype` in the part's scalar metadata. The group size is a multiple of the vector dimension. `flat` has one codebook. `additive` sums full-dimensional entries. `product` concatenates entries for equal-sized consecutive coordinate partitions. Index width `b` gives exactly `2^b` entries.

The part body starts with the group scale stream and then one index stream per subdictionary in declared order. Each stream is packed least significant bit first, rounded to a byte independently, and uses zero high padding. Each row is padded to a full scale group before the next row starts. Decoding trims each row to the stored column count.

The optional alphabet sidecar stores the tables consecutively in declared order, with each entry's coordinates contiguous. Coefficients are little-endian FP16 or signed INT8 multiplied by 1/16. Reduced scale fields reserve code zero for zero. Other codes decode as `2^((code−2^(b−1)) × step)` with step 0.4 for four bits and 0.125 for six bits. Eight-bit scales use the existing E4M4 table. Every scale is multiplied by the stored positive global normalization.

Nominal BPW equals the sum of the index widths divided by vector dimension, plus scale bits divided by the group size. Sidecars, part headers, byte and row padding, and other archive metadata count at their serialized sizes. See the [vector experiments](results/V0.7.2.md).
