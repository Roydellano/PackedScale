"""Collect activation diagonal statistics using separate FineWeb-Edu text."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.calibration.diagonal import diagonal_statistics
from src.calibration.sequential import sequential_diagonal
from src.formats.codec import HIERARCHICAL
from src.formats.scales import SCALE_NAMES
from .checkpoint import load_model
from .data import CALIBRATION, text_windows
from .source import MODEL_ID, REVISION, locate


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--sequences", type=int, default=128)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/model/diagonal.npz"))
    parser.add_argument("--smoke", action="store_true", help="permit shorter runs for integration verification")
    parser.add_argument("--sequential", action="store_true", help="replay each quantized decoder prefix")
    parser.add_argument("--format", choices=HIERARCHICAL, default="mxt-h2")
    parser.add_argument("--scale", choices=SCALE_NAMES[:-1], default="e4m4")
    parser.add_argument("--ratio", type=float, default=2.)
    parser.add_argument("--method", choices=("fast", "exact"), default="fast")
    parser.add_argument("--search-device", default="cpu")
    args = parser.parse_args()
    if not args.smoke and not (128 <= args.sequences <= 512 and 512 <= args.length <= 2048):
        parser.error("calibration requires 128–512 sequences of 512–2048 tokens")
    if min(args.sequences, args.length) < 1:
        parser.error("sequence count and length must be positive")
    snapshot = locate(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    windows = text_windows(tokenizer, CALIBRATION, args.length, limit=args.sequences, seed=args.seed)
    model = load_model(snapshot, args.device)
    inputs = (ids[:-1] for ids in windows)
    if args.sequential:
        stats, used = sequential_diagonal(model, list(inputs), codec=args.format, scale=args.scale,
                                         ratio=args.ratio, method=args.method, search_device=args.search_device)
    else:
        stats, used = diagonal_statistics(model, inputs)
    if used != args.sequences:
        raise RuntimeError(f"calibration produced {used} sequences, expected {args.sequences}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"dataset": CALIBRATION, "model": args.model, "revision": args.revision,
                           "seed": args.seed, "sequences": used, "length": args.length,
                           "sequential": args.sequential, "format": args.format, "scale": args.scale,
                           "ratio": args.ratio, "method": args.method})
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **stats, __metadata__=metadata)
    temporary.replace(args.output)
    print(f"Collected {len(stats)} diagonals from {used} sequences", flush=True)


if __name__ == "__main__":
    main()
