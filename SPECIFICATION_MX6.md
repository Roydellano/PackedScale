# MX6 six-level microscaling

MX6 uses the [scalar part layout](SPECIFICATION_MXI2.md#scalar-part-layout) with family `mx6`. The ordered dictionary is usually `{-B,-A,-1,+1,+A,+B}`. Integer pairs `(A,B)` include `(2,3)`, `(2,4)` and `(3,6)`. The zero-containing control uses `{-4,-2,-1,0,+1,+3}`. Learned coefficients use normalized FP16.

| Packing | Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|---:|
| 3×8 | 120 | 320 | 8 | 2.7333 |
| 3×8 | 60 | 160 | 8 | 2.8000 |
| 3×8 | 30 | 80 | 8 | 2.9333 |
| 3×8 | 15 | 40 | 8 | 3.2000 |
| 5×13 | 120 | 312 | 8 | 2.6667 |
| 5×13 | 60 | 156 | 8 | 2.7333 |
| 5×13 | 40 | 104 | 8 | 2.8000 |
| 5×13 | 30 | 78 | 8 | 2.8667 |

Each 3×8 word is a byte in [0,215]. The 5×13 words range from 0 to 7,775 and can cross byte boundaries. The first weight is the least significant radix-6 digit. A full 3×8 table uses 768 bytes at three bytes per address. A full 5×13 table uses 40 KiB at five bytes per address. A symmetric book allows three signed magnitude sums. Integer power-of-two coefficients allow shifts. Arbitrary FP16 coefficients require lookup or multiplication after partial accumulation.
