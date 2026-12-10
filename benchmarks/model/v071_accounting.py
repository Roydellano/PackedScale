"""Reconcile scalar archive bytes with the serialized block and tensor inventory."""

import argparse
import json
import math
from pathlib import Path
import struct

from benchmarks.metrics import write_json
from src.formats.scalar import Layout


def inspect(archive):
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layout = Layout(**manifest["scalar_metadata"]["layout"])
    nominal = layout.nominal_bpw
    stats = dict(weight_bytes=0, scale_bytes=0, padding_weights=0, stream_padding_bits=0, retained_raw_bytes=0,
                 tensor_header_bytes=0, inline_dictionary_bytes=0, scale_dictionary_bytes=0, parts=0)
    with (archive / "weights.bin").open("rb") as stream:
        for tensor in manifest["tensors"]:
            if tensor["encoding"] == "raw":
                stats["retained_raw_bytes"] += tensor["bytes"]
                continue
            offset = tensor["offset"]
            rows_seen = 0
            for size in tensor["parts"]:
                stream.seek(offset)
                prefix = stream.read(8)
                if prefix[:4] != b"MXW1":
                    raise ValueError(f"missing MXW1 signature in {archive}")
                header_size = struct.unpack_from("<I", prefix, 4)[0]
                header = json.loads(stream.read(header_size))
                rows, cols = header["shape"]
                group = layout.group or cols
                block_count = rows * math.ceil(cols / group)
                stats["padding_weights"] += block_count * group - rows * cols
                weights_per_word, word_bits = layout.word
                weight_bits = (block_count * group // weights_per_word) * word_bits
                scale_bits = (block_count * layout.scale_bits if layout.scale_bits
                              else rows * 32 if layout.external == "channel" else 0)
                weight_bytes = (weight_bits + 7) // 8
                scale_bytes = (scale_bits + 7) // 8
                alphabet = header.get("alphabet_bytes", 0)
                table = header.get("codebook_bytes", 0)
                counted = 8 + header_size + alphabet + table + weight_bytes + scale_bytes
                if counted != size or cols != math.prod(tensor["shape"][1:]):
                    raise ValueError(f"scalar part size mismatch in {archive}: {tensor['name']}")
                stats["weight_bytes"] += weight_bytes
                stats["scale_bytes"] += scale_bytes
                stats["stream_padding_bits"] += 8 * (weight_bytes + scale_bytes) - weight_bits - scale_bits
                stats["tensor_header_bytes"] += 8 + header_size
                stats["inline_dictionary_bytes"] += alphabet
                stats["scale_dictionary_bytes"] += table
                stats["parts"] += 1
                offset += size
                rows_seen += rows
            if offset - tensor["offset"] != tensor["bytes"] or rows_seen != tensor["shape"][0]:
                raise ValueError(f"scalar tensor inventory mismatch in {archive}")
    stats["sidecar_dictionary_bytes"] = (archive / "scalar-codebooks.bin").stat().st_size
    stats["manifest_bytes"] = manifest_path.stat().st_size
    stats["asset_bytes"] = sum(p.stat().st_size for p in archive.iterdir()
                               if p.is_file() and p.name not in {"scalar-codebooks.bin", "manifest.json", "weights.bin"})
    total = sum(value for key, value in stats.items() if key.endswith("_bytes"))
    actual = sum(path.stat().st_size for path in archive.iterdir() if path.is_file())
    if total != actual:
        raise ValueError(f"unaccounted storage in {archive}: {actual - total} bytes")
    return {"archive_bytes": actual, "archive_bpw": 8 * actual / manifest["parameter_count"],
            "nominal_bpw": nominal, "parameters": manifest["parameter_count"],
            "quantized_parameters": manifest["quantized_parameters"], "coverage": manifest["quantized_coverage"],
            **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("results/v071/storage-accounting.json"))
    args = parser.parse_args()
    write_json(args.output, {p.name.removeprefix("v071-"): inspect(p)
                            for p in sorted(args.root.glob("v071-*")) if (p / "manifest.json").is_file()})


if __name__ == "__main__":
    main()
