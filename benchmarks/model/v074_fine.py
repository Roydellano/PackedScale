"""Measure the concentration of matched, serialized precision gains within tensors."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize
from .mxda import Inventory, active, component
from .source import REVISION, Snapshot, layer_index
from .v071 import CALIBRATION
from .v074 import DEFAULT_TIERS
from .vector_books import load_diagonal


def decode_prefix(inventory, name, tier, rows, columns):
    item = inventory.entries[tier][name]
    blocks = []
    remaining = rows
    with (inventory.paths[tier] / "weights.bin").open("rb") as source:
        source.seek(item["offset"])
        for length in item["parts"]:
            packet = Encoded.from_bytes(source.read(length))
            if "scalar_table" in item:
                packet = replace(packet, alphabet=inventory.dictionary(tier, "scalar_table", item["scalar_table"]))
            blocks.append(dequantize(packet, dtype=np.float32)[:remaining, :columns].copy())
            remaining -= len(blocks[-1])
            if not remaining:
                return np.concatenate(blocks)
    raise ValueError(f"insufficient matrix rows for {name}")


def mask_error(low, high, height, width, fraction, rng):
    rows, columns = low.shape[1:]
    shape = (len(low), rows//height, height, columns//width, width)
    lower_error = low.reshape(shape).sum((2, 4)).ravel()
    upper_error = high.reshape(shape).sum((2, 4)).ravel()
    gain = lower_error - upper_error
    number = int(len(gain)*fraction)
    chosen = np.argsort(-gain, kind="stable")[:number]
    random = rng.choice(len(gain), size=number, replace=False)
    selector = (len(gain)+7)//8
    return {"locations": len(gain), "upgraded_locations": number, "upgraded_weights": number*height*width,
            "selector_bytes_uncompressed": selector, "weighted_sse": float(lower_error.sum()-gain[chosen].sum()),
            "random_matched_weight_sse": float(lower_error.sum()-gain[random].sum()),
            "uniform_lower_sse": float(lower_error.sum()), "uniform_higher_sse": float(upper_error.sum()),
            "fraction_of_uniform_gain": float(gain[chosen].sum()/max(gain.sum(), 1e-20))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    low, high = "quinary24", "septenary48"
    inventory = Inventory({tier: DEFAULT_TIERS[tier] for tier in (low, high)})
    diagonal = load_diagonal(CALIBRATION)
    rows, columns = 512, 1536
    tensors = []
    lower_errors, higher_errors = [], []
    with Snapshot(args.model) as source:
        for family in ("linear-attention", "full-attention", "gate_proj", "up_proj"):
            candidates = [name for name, entry in inventory.entries[low].items()
                          if name in diagonal and active(name) and component(name) == family
                          and len(entry["shape"]) == 2 and entry["shape"][0] >= rows
                          and math.prod(entry["shape"][1:]) >= columns and entry["encoding"] != "raw"]
            for layer in (5, 12, 21):
                name = min(candidates, key=lambda n: (abs(layer-layer_index(n)), n))
                candidates.remove(name)
                x = source.tensors[name][:rows, :columns].float().numpy()
                w = diagonal[name][:columns]
                lower_errors.append((decode_prefix(inventory, name, low, rows, columns)-x)**2*w)
                higher_errors.append((decode_prefix(inventory, name, high, rows, columns)-x)**2*w)
                tensors.append(name)
    base, upgraded = np.asarray(lower_errors, dtype=np.float64), np.asarray(higher_errors, dtype=np.float64)
    layouts = [(rows, columns), *((n, columns) for n in (16, 32, 64, 128, 256)),
               (16, 256), (32, 128), (32, 256), (64, 128), (64, 256)]
    result = {f"{height}x{width}": mask_error(base, upgraded, height, width, .25, np.random.default_rng(1729))
              for height, width in layouts}
    write_json(args.output, {"revision": REVISION, "seconds": perf_counter()-start, "tensors": tensors,
                             "sample_shape": [rows, columns], "uniform_tiers": [low, high],
                             "window": "top-left area of each tensor", "granularity": result,
                             "scope": "local diagnostic on already serialized reconstructions"})


if __name__ == "__main__":
    main()
