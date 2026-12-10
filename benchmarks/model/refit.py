"""Export selected block-Hessian matrices from a measured covariance bank."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded
from src.quantization.hessian import BLOCK_WIDTHS, quantize_hessian, restrict_blocks
from .source import MODEL_ID, REVISION, Snapshot, locate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--projection", action="append", required=True, metavar="NAME:WIDTH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=0, help="zero refits all rows")
    parser.add_argument("--panel-rows", type=int, default=512)
    parser.add_argument("--damp", type=float, default=.01)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--activation-order", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    metadata = json.loads((args.bank / "manifest.json").read_text())
    if metadata["revision"] != args.revision or args.rows < 0 or args.panel_rows < 1:
        parser.error("incompatible covariance bank or row counts")
    with Snapshot(locate(args.model, args.revision)) as source:
        for spec in args.projection:
            begin = perf_counter()
            name, width = spec.rsplit(":", 1)
            width = int(width)
            if width not in BLOCK_WIDTHS or name not in metadata["counts"]:
                parser.error(f"invalid projection or block width {spec}")
            tensor = source.tensors[name + ".weight"]
            rows, features = tensor.get_shape()
            indices = (np.arange(rows) if args.rows == 0 else
                       np.linspace(0, rows - 1, min(rows, args.rows), dtype=int))
            covariance = np.load(args.bank / (name + ".weight.npy"), mmap_mode="r", allow_pickle=False)
            blocks = restrict_blocks(covariance, width, features)
            parts = []
            for start in range(0, len(indices), args.panel_rows):
                subset = indices[start:start + args.panel_rows]
                if args.rows == 0:
                    x = tensor[int(subset[0]):int(subset[-1]) + 1].float().numpy()
                else:
                    x = np.concatenate([tensor[int(i):int(i) + 1].float().numpy() for i in subset])
                packet = quantize_hessian(x, blocks, block_width=width, damp=args.damp, sweeps=args.sweeps,
                                          activation_order=args.activation_order, device=args.device)
                parts.append(packet.payload)
            combined = Encoded((len(indices), features), "mxt-h2", b"".join(parts))
            destination = args.output / name
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "hessian.mxw").write_bytes(combined.to_bytes())
            write_json(destination / "results.json", {"settings": {"projection": name, "revision": args.revision,
                       "hessian_width": width, "damping": args.damp, "sweeps": args.sweeps,
                       "activation_order": args.activation_order, "bank": str(args.bank)},
                       "rows": indices.tolist(), "seconds": perf_counter() - begin,
                       "archive_bpw": len(combined.to_bytes()) * 8 / (len(indices) * features)})
            print(f"{name} refit {len(indices)} rows in {perf_counter() - begin:.1f}s", flush=True)


if __name__ == "__main__":
    main()
