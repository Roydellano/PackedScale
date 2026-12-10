# MX7 seven-level microscaling and the INT3 control

MX7 uses the [scalar part layout](SPECIFICATION_MXI2.md#scalar-part-layout) with family `mx7`. The typical dictionary is `{-B,-A,-1,0,+1,+A,+B}`. Integer pairs `(A,B)` include `(2,3)`, `(2,4)` and `(3,6)`. Learned symmetric books retain the central zero and use normalized FP16 coefficients.

| Packing | Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|---:|
| Direct 3-bit | 16 | 48 | 8 | 3.500 |
| Direct 3-bit | 32 | 96 | 8 | 3.250 |
| Direct 3-bit | 40 | 120 | 8 | 3.200 |
| Dense 10×29 | 80 | 232 | 8 | 3.000 |
| Dense 10×29 | 40 | 116 | 8 | 3.100 |
| Dense 10×29 | 20 | 58 | 8 | 3.300 |

Direct code 7 is reserved. A dense word stores ten radix-7 digits as an integer from 0 to 282,475,248. Its fixed width permits arithmetic random access, including groups that start at a sub-byte offset. Decoding can use arithmetic div/mod by constants or small radix sub-tables. An integer symmetric book allows three signed partial sums and a skip for zeros. Arbitrary FP16 coefficients require lookup or multiplication after partial accumulation.

INT3 uses family `int3` and all eight direct code values. The uniform control maps a code to `code−4`. The symmetric control maps a code to `2×code−7`. The learned control uses the same three-bit word layout with FP16 dictionary coefficients.

## V0.7.3 compact words

A `KxB` packing stores the integer `Σ digit[j] × 7^j` in `B` bits, with the first digit in the least significant position. A stream of fixed-size words is packed little-endian, including at widths above 32 bits. Values at or above `7^K` and nonzero trailing pad bits are invalid. The scale group must contain an integer number of words. Row tails are padded to a whole scale group and trimmed to the stored shape on decode.

| Weights per word | Bits | Weight BPW |
|---:|---:|---:|
| 2 | 6 | 3.0000 |
| 4 | 12 | 3.0000 |
| 5 | 15 | 3.0000 |
| 6 | 17 | 2.8333 |
| 8 | 23 | 2.8750 |
| 10 | 29 | 2.9000 |
| 16 | 45 | 2.8125 |

The six-weight form splits into two three-weight subtables using div/mod by 343. A 48-weight group with an eight-bit scale and a 24-weight group with a four-bit scale both give 3.0000 nominal BPW with six-weight words. An existing 80-weight group can move from `10x29` to `16x45` while retaining its scale codes, scale values and dictionary. The same group cannot use six-weight words. See [numerical repacking measurements](results/V0.7.3.md).
