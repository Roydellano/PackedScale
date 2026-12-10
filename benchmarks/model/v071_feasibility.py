"""Measure host decoding and verify the MXI2 sign-and-magnitude arithmetic."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import bf16_bits
from src.formats.scalar import FAMILIES, Layout, encode, fields, unpack_digits


def arithmetic(rng, groups, width):
    digits = rng.integers(0, 4, size=(groups, width), dtype=np.int32)
    sign = (digits >> 1) * 2 - 1
    large = 1 ^ ((digits ^ (digits >> 1)) & 1)
    integers = rng.integers(-128, 128, size=(groups, width), dtype=np.int32)
    activations = ((bf16_bits(rng.normal(size=digits.shape)) * np.uint32(65536))
                   .astype(np.uint32).view(np.float32))
    results = {}
    for ratio in (2, 4, 8, math.sqrt(8)):
        levels = np.array([-ratio, -1, 1, ratio])
        q = activations * sign
        unit = (q * (1 - large)).sum(1, dtype=np.float32)
        outer = (q * large).sum(1, dtype=np.float32)
        direct = (activations * levels[digits]).sum(1)
        split = unit + np.float32(ratio) * outer
        row = {"bf16_fp32_max_abs_delta": float(np.max(np.abs(direct - split))),
               "max_integer_partial_magnitude": width * 128, "max_integer_combined_magnitude": ratio * width * 128}
        if ratio in (2, 4, 8):
            q = integers * sign
            unit = (q * (1 - large)).sum(1, dtype=np.int32)
            outer = (q * large).sum(1, dtype=np.int32)
            reference = (integers * levels[digits]).sum(1)
            split = unit + (outer << int(math.log2(ratio)))
            row["int8_shift_exact"] = bool(np.array_equal(reference, split))
            if not row["int8_shift_exact"]:
                raise ValueError("MXI2 sign and magnitude decomposition did not match")
        results[str(ratio)] = row
    return results


def cost(layout):
    radix = FAMILIES[layout.family]
    entries, bits = layout.word
    phases = [i * bits % 8 for i in range(8 // math.gcd(bits, 8))]
    return {"levels": radix, "word_bits": bits, "digits_per_word": entries,
            "words_per_4096_weights": 4096 / entries, "scales_per_4096_weights": 4096 / layout.group,
            "possible_unaligned_word_offsets": phases,
            "byte_straddling_direct_codes_fraction": sum(p + bits > 8 for p in phases)/len(phases) if entries == 1 else None,
            "naive_look_up_bytes": radix ** entries * entries if entries > 1 else radix,
            "serial_digit_extractions_per_word": entries - 1 if entries > 1 else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v071/feasibility.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(1729)
    cases = (Layout("mxi2", 40), Layout("mxq-scalar", 40, 8, "5x12"), Layout("mxq-scalar", 39, 8, "3x7"),
             Layout("mxq-scalar", 36, 8, "6x14"), Layout("mx6", 60, 8, "3x8"), Layout("mx6", 60, 8, "5x13"),
             Layout("mx7", 80, 8, "10x29"), Layout("mx7", 40), Layout("int3", 40))
    result = {}
    for layout in cases:
        width = math.lcm(layout.group, 64) * 16
        x = rng.normal(0, .02, (max(1, 1_000_000//width), width)).astype(np.float32)
        count = FAMILIES[layout.family]
        packet = encode(x, layout, np.linspace(-3, 3, count))
        payload = packet.payload[x.size//layout.group:]
        times = []
        for i in range(9):
            started = perf_counter()
            digits = unpack_digits(payload, x.size, layout)
            times.append(perf_counter() - started)
            if not i:
                np.testing.assert_equal(digits, fields(packet)[4].ravel())
        result[f"{layout.family}-{layout.packing}"] = {**cost(layout), "group": layout.group,
                                                        "host_decoded_weights": x.size,
                                                        "host_digits_per_second_median": x.size / np.median(times)}
    write_json(args.output, {"int8_and_bf16": arithmetic(rng, 4096, 128), "layout_cost": result,
                             "scope": "NumPy host extraction only. Static GPU work estimates."})


if __name__ == "__main__":
    main()
