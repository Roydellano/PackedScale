"""Materialize token windows once for matched, offline recovery experiments."""

import argparse
from itertools import islice
from pathlib import Path

from benchmarks.metrics import write_json
from .data import CALIBRATION, EVALUATION, text_windows
from .source import MODEL_ID, REVISION, locate


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--skip-windows", type=int, default=0, help="skip earlier complete windows in the same stream")
    parser.add_argument("--corpus", choices=(*EVALUATION, "calibration"), required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.length, args.windows) < 1 or args.skip_windows < 0:
        parser.error("window count and length must be positive and skip must be nonnegative")
    tokenizer = AutoTokenizer.from_pretrained(locate(args.model, args.revision))
    dataset = CALIBRATION if args.corpus == "calibration" else EVALUATION[args.corpus]
    stream = text_windows(tokenizer, dataset, args.length, limit=args.skip_windows + args.windows,
                          seed=args.seed if args.corpus == "calibration" else None)
    rows = list(islice(stream, args.skip_windows, args.skip_windows + args.windows))
    if len(rows) != args.windows:
        raise ValueError(f"expected {args.windows} windows, found {len(rows)}")
    write_json(args.output, {"settings": {**vars(args), "output": str(args.output), "dataset": dataset}, "windows": rows})


if __name__ == "__main__":
    main()
