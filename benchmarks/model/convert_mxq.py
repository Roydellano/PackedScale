"""Repack an H2.8 archive into MXQ-2.6 and verify its reconstructed weights."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize
from src.formats.quinary import convert_h28
from .checkpoint import ASSETS, load_model, storage_report
from .data import cached_windows
from .evaluate import _trace, perplexity


def convert(source, output):
    source, output = Path(source), Path(output)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "mxt-h2.8" or output.exists():
        raise ValueError("expected an H2.8 archive and an unused output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    inventory = []
    checked = 0
    with tempfile.TemporaryDirectory(prefix=".conversion-", dir=output.parent) as temporary:
        stage = Path(temporary) / "archive"
        stage.mkdir()
        for name in ASSETS:
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        with (source / "weights.bin").open("rb") as infile, (stage / "weights.bin").open("wb") as outfile:
            for i, original in enumerate(manifest["tensors"], 1):
                entry = {**original, "offset": outfile.tell()}
                infile.seek(original["offset"])
                if entry["encoding"] == "raw":
                    data = infile.read(entry["bytes"])
                    if len(data) != entry["bytes"]:
                        raise ValueError(f"truncated retained tensor {entry['name']}")
                    outfile.write(data)
                else:
                    sizes = []
                    for length in original["parts"]:
                        data = infile.read(length)
                        if len(data) != length:
                            raise ValueError(f"truncated packed tensor {entry['name']}")
                        old = Encoded.from_bytes(data)
                        stored = convert_h28(old).to_bytes()
                        new = Encoded.from_bytes(stored)
                        if not np.array_equal(dequantize(old), dequantize(new)):
                            raise ValueError(f"value mismatch in {entry['name']}")
                        checked += int(np.prod(new.shape))
                        outfile.write(stored)
                        sizes.append(len(stored))
                    entry.update({"parts": sizes, "encoding": "mxq-2.6", "conversion": "h28-quinary"})
                entry["bytes"] = outfile.tell() - entry["offset"]
                inventory.append(entry)
                if i % 100 == 0:
                    print(f"Converted and verified {i}/{len(manifest['tensors'])} tensors", flush=True)
            payload = outfile.tell()
        if checked != manifest["quantized_parameters"]:
            raise ValueError("converted matrix coverage differs from H2.8")
        metadata = {**manifest, "format": "mxq-2.6", "converted_from": str(source),
                    "conversion_seconds": perf_counter() - start, "payload_bytes": payload,
                    "payload_bpw": 8 * payload / manifest["parameter_count"], "tensors": inventory}
        write_json(stage / "manifest.json", metadata)
        stage.rename(output)
    return {"verified_quantized_weights": checked, "source": storage_report(source), "converted": storage_report(output),
            "conversion_seconds": metadata["conversion_seconds"], "revision": manifest["revision"]}


def verify_logits(source, output, windows, device):
    import torch

    start = perf_counter()
    teacher = load_model(source, device, archive=True)
    traces = [_trace(teacher, row, 8)[0] for row in windows]
    source_scores = perplexity(teacher, windows)
    cuda = teacher.device.type == "cuda"
    peak = torch.cuda.max_memory_allocated(teacher.device) if cuda else None
    del teacher
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    student = load_model(output, device, archive=True)
    count = 0
    for window, expected in zip(windows, traces, strict=True):
        logits = _trace(student, window, 8)[0]
        if not torch.equal(expected, logits):
            raise ValueError("logits differ after lossless quinary repacking")
        count += len(logits)
    converted_scores = perplexity(student, windows)
    if source_scores != converted_scores:
        raise ValueError("perplexity differs after lossless quinary repacking")
    return {"exact_logit_positions": count, "source_perplexity": source_scores,
            "converted_perplexity": converted_scores, "gpu_wall_hours": (perf_counter() - start) / 3600 if cuda else 0.,
            "peak_cuda_allocated_bytes": max(peak, torch.cuda.max_memory_allocated(student.device)) if cuda else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify-windows", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.verify_only:
        if args.verify_windows is None:
            parser.error("--verify-only requires cached held-out windows")
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = convert(args.source, args.output)
        write_json(args.report, report)
    if args.verify_windows:
        windows = cached_windows(args.verify_windows, "wikitext2", report["revision"], 512, 2)
        report["runtime_verification"] = verify_logits(args.source, args.output, windows, args.device)
        write_json(args.report, report)
    print(f"MXQ archive {report['converted']['bpw']:.6f} BPW, H2.8 {report['source']['bpw']:.6f} BPW")


if __name__ == "__main__":
    main()
