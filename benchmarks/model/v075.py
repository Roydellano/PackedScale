"""Account for full, text-only and active inventories across MXW1 and GGUF."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys

from benchmarks.metrics import write_json
from .mxda import DICTIONARIES, active
from .source import REVISION, Snapshot


def scope(name):
    if ".visual." in name:
        return "vision"
    return "active-text" if active(name) else "inactive-mtp"


def add(profiles, category, encoding, count, size):
    stats = profiles.setdefault(category, {"parameters": 0, "stored_bytes": 0,
                                           "quantized_parameters": 0, "types": {}})
    stats["parameters"] += count
    stats["stored_bytes"] += size
    if encoding not in ("raw", "BF16", "F16", "F32", "F64"):
        stats["quantized_parameters"] += count
    kind = stats["types"].setdefault(encoding, {"parameters": 0, "bytes": 0})
    kind["parameters"] += count
    kind["bytes"] += size


def summarize(profiles, districts, **overhead):
    joined = [profiles.get(group, {}) for group in districts]
    result = {key: sum(g.get(key, 0) for g in joined)
              for key in ("parameters", "stored_bytes", "quantized_parameters")}
    result.update(**overhead)
    result["effective_bytes"] = result["stored_bytes"] + sum(overhead.values())
    result["effective_bpw"] = 8 * result["effective_bytes"] / result["parameters"]
    return result


def mxt(path):
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if meta["revision"] != REVISION:
        raise ValueError(f"unexpected archive revision for {path}")
    profiles = {}
    books = defaultdict(set)
    for item in meta["tensors"]:
        group = scope(item["name"])
        add(profiles, group, item["encoding"], math.prod(item["shape"]), item["bytes"])
        for key, file in DICTIONARIES.items():
            if key in item:
                ref = item[key]
                books[group].add((file, ref["offset"], ref["bytes"]))
    overhead = {file for file in DICTIONARIES.values()}
    overhead.add("weights.bin")
    assets = sum(p.stat().st_size for p in path.iterdir() if p.is_file() and p.name not in overhead)
    full = summarize(profiles, profiles.keys(), archive_overhead=assets,
                     dictionaries=sum((path / f).stat().st_size for f in DICTIONARIES.values() if (path / f).exists()))
    text = summarize(profiles, ("active-text", "inactive-mtp"), archive_overhead=assets,
                     dictionaries=sum(b[2] for b in books["active-text"] | books["inactive-mtp"]))
    live = summarize(profiles, ("active-text",), dictionaries=sum(b[2] for b in books["active-text"]))
    if full["effective_bytes"] != sum(f.stat().st_size for f in path.iterdir() if f.is_file()):
        raise ValueError(f"unaccounted MXW1 bytes for {path}")
    return {"inventory": profiles, "full": full, "text-only": text, "active": live,
            "text-only_basis": "stored ranges and attributable dictionaries, original tokenizer and manifest charge"}


def bf16(path):
    widths = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4,
              "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    groups = {}
    with Snapshot(path) as source:
        for name, tensor in source.tensors.items():
            count = math.prod(tensor.get_shape())
            encoding = tensor.get_dtype()
            add(groups, scope(name), "raw", count, count * widths[encoding])
    payload = sum(g["stored_bytes"] for g in groups.values())
    overhead = sum(p.stat().st_size for p in path.iterdir() if p.is_file()) - payload
    return {"inventory": groups, "full": summarize(groups, groups, archive_overhead=overhead),
            "text-only": summarize(groups, ("active-text", "inactive-mtp"), archive_overhead=overhead),
            "active": summarize(groups, ("active-text",))}


def native(path, full_source_vision, vision_attachment_bytes):
    import gguf

    profiles = {}
    for tensor in gguf.GGUFReader(path).tensors:
        category_name = "inactive-mtp" if tensor.name.startswith("blk.32.") else "active-text"
        add(profiles, category_name, tensor.tensor_type.name, int(tensor.n_elements), int(tensor.n_bytes))
    data = sum(p["stored_bytes"] for p in profiles.values())
    overhead = path.stat().st_size - data
    text_only = summarize(profiles, profiles.keys(), archive_overhead=overhead)
    live = summarize(profiles, ("active-text",))
    full = None
    if vision_attachment_bytes:
        profiles["vision"] = {**full_source_vision, "stored_bytes": vision_attachment_bytes,
                              "quantized_parameters": 0, "types": {"BF16/F32 safetensors attachment": {
                                  "parameters": full_source_vision["parameters"], "bytes": vision_attachment_bytes}}}
        full = summarize(profiles, profiles.keys(), archive_overhead=overhead)
    return {"inventory": profiles, "full": full, "text-only": text_only, "active": live,
            "text-only_basis": "serialized GGUF file", "full_basis": "GGUF plus a common original-precision vision attachment"}


def shared_mtp(profile, attachment_bytes):
    inventory = profile["inventory"]
    groups = {**inventory, "inactive-mtp": {**inventory["inactive-mtp"], "stored_bytes": attachment_bytes,
                                           "quantized_parameters": 0}}
    base = profile["text-only"]
    overhead = {"archive_overhead": base.get("archive_overhead", 0),
                "dictionaries": profile["active"].get("dictionaries", 0)}
    common = summarize(groups, ("active-text", "inactive-mtp"), **overhead)
    common["basis"] = "active text ranges plus original archive metadata and common original-precision MTP attachment"
    return common


def write_attachments(snapshot, destination):
    from safetensors.torch import save_file

    destination.mkdir(parents=True, exist_ok=True)
    with Snapshot(snapshot) as source:
        for group, filename in (("vision", "vision.safetensors"), ("inactive-mtp", "mtp.safetensors")):
            path = destination / filename
            if path.is_file():
                continue
            tensors = {name: tensor[:] for name, tensor in source.tensors.items() if scope(name) == group}
            if not tensors:
                raise ValueError(f"source did not contain {group} tensors")
            metadata = {"source_revision": REVISION} if group == "inactive-mtp" else None
            save_file(tensors, path, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gguf-dir", type=Path, default=Path(".cache/v071-gguf"))
    parser.add_argument("--gguf-python", type=Path, default=Path(".cache/llama-cpp-v1.1.1/gguf-py"))
    parser.add_argument("--vision-attachment", type=Path)
    parser.add_argument("--mtp-attachment", type=Path)
    parser.add_argument("--write-attachments", type=Path)
    parser.add_argument("--snapshot", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    if args.write_attachments:
        write_attachments(args.snapshot, args.write_attachments)
        args.vision_attachment = args.write_attachments / "vision.safetensors"
        args.mtp_attachment = args.write_attachments / "mtp.safetensors"
    sys.path.insert(0, str(args.gguf_python.resolve()))
    archives = {p.name: mxt(p) for p in args.archives}
    vision = next(iter(archives.values()))["inventory"].get("vision", {})
    attachment = args.vision_attachment.stat().st_size if args.vision_attachment else None
    gguf = {p.stem: native(p, vision, attachment) for p in args.gguf_dir.rglob("*.gguf")
            if p.name != "imatrix.gguf"}
    if args.mtp_attachment:
        mtp_bytes = args.mtp_attachment.stat().st_size
        for profile in (*archives.values(), *gguf.values()):
            profile["text-common-mtp"] = shared_mtp(profile, mtp_bytes)
    attachments = {}
    for name, path in (("vision", args.vision_attachment), ("mtp", args.mtp_attachment)):
        if path:
            with path.open("rb") as stream:
                attachments[name] = {"bytes": path.stat().st_size, "sha256": file_digest(stream, "sha256").hexdigest()}
    write_json(args.output, {"revision": REVISION, "mxt": archives, "gguf": gguf, "attachments": attachments,
                             "bf16": bf16(args.snapshot)})


if __name__ == "__main__":
    main()
