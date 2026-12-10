"""Evaluate same-checkpoint GGUF controls with cached Qwen token IDs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from .data import cached_windows
from .pareto import paired_ppl
from .source import REVISION

TYPES = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K")


def prepare(folder):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(".cache/qwen35-4b-base")
    cache = Path(".cache/recovery")
    with (cache / "calibration.json").open(encoding="utf-8") as stream:
        calibration = json.load(stream)
    if calibration["settings"]["revision"] != REVISION:
        raise ValueError("calibration cache revision mismatch")
    docs = calibration["windows"]
    text = [tokenizer.decode(window, clean_up_tokenization_spaces=False) for window in docs[:32]]
    (folder / "calibration.txt").write_text("\n\n".join(text), encoding="utf-8")
    for corpus in ("wikitext2", "c4"):
        windows = cached_windows(cache / f"{corpus}.json", corpus, REVISION, 512, 32)
        (folder / f"{corpus}.tokens").write_text("".join(" ".join(map(str, w)) + "\n" for w in windows), encoding="ascii")


def inventory(path):
    import gguf

    reader = gguf.GGUFReader(path)
    groups = defaultdict(lambda: {"parameters": 0, "bytes": 0, "tensors": 0})
    for tensor in reader.tensors:
        group = groups[tensor.tensor_type.name]
        group["parameters"] += int(tensor.n_elements)
        group["bytes"] += int(tensor.n_bytes)
        group["tensors"] += 1
    count = sum(r["parameters"] for r in groups.values())
    unquantized = int(sum(groups[key]["parameters"] for key in ("F32", "F16", "BF16") if key in groups))
    return {"tensors": groups, "parameters": count, "coverage": (count - unquantized) / count,
            "archive_bytes": path.stat().st_size, "archive_bpw": path.stat().st_size * 8 / count}


def score(scorer, bin_dir, archive, windows, log, layers):
    started = perf_counter()
    with log.open("w", encoding="utf-8") as error:
        result = subprocess.run([scorer, bin_dir, archive, windows, str(layers)],
                                stdout=subprocess.PIPE, stderr=error, text=True, check=True)
    matrix = np.array([[float(a), int(b)] for a, b in (line.split(",") for line in result.stdout.splitlines())])
    if matrix.shape != (32, 2) or not np.all(matrix[:, 1] == 512):
        raise ValueError("external scorer did not evaluate the matched 32 windows")
    rng = np.random.default_rng(1729)
    resampled = rng.integers(len(matrix), size=(1000, len(matrix)))
    samples = matrix[resampled]
    return {"perplexity": float(np.exp(matrix[:, 0].sum() / matrix[:, 1].sum())),
            "bootstrap_ci95": np.exp(np.quantile(samples[:, :, 0].sum(1)/samples[:, :, 1].sum(1), [.025, .975])).tolist(),
            "window_losses": matrix.tolist(), "tokens": int(matrix[:, 1].sum()), "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--bin", type=Path, default=Path(".cache/llama-b12977-vulkan"))
    parser.add_argument("--scorer", type=Path, default=Path(".cache/v071_gguf_score.exe"))
    parser.add_argument("--work", type=Path, default=Path(".cache/v071-gguf"))
    parser.add_argument("--source", type=Path, default=Path(".cache/v071-qwen35-bf16.gguf"))
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--retain-mtp", action="store_true", help="keep the inactive Qwen MTP block in BF16")
    parser.add_argument("--reference", type=Path, help="reuse the BF16 score from the identical runtime and token windows")
    parser.add_argument("--types", default=",".join(TYPES))
    parser.add_argument("--layers", type=int, default=99)
    parser.add_argument("--output", type=Path, default=Path("results/v071/gguf.json"))
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(work)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    corpora = ("wikitext2", "c4")
    protocol = {"revision": REVISION, "runtime": "llama.cpp b12977, Vulkan", "gpu_layers": args.layers,
                "source": str(args.source), "imatrix": str(args.imatrix) if args.imatrix else None,
                "window_sha256": {corpus: sha256((work / f"{corpus}.tokens").read_bytes()).hexdigest() for corpus in corpora}}
    artifacts = work
    log_prefix = "gguf"
    if args.retain_mtp:
        protocol["mtp"] = "blk.32 retained at BF16 for matrices without an importance matrix"
        artifacts = work / "retain-mtp"
        artifacts.mkdir(exist_ok=True)
        log_prefix += "-mtp-bf16"
    results = {}
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous["protocol"] != protocol:
            parser.error("GGUF resume protocol mismatch")
        results = previous["results"]
    elif args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if any(reference["protocol"].get(key) != protocol[key] for key in (
                "revision", "runtime", "gpu_layers", "source", "window_sha256")):
            parser.error("GGUF reference differs in source, runtime, or evaluation windows")
        results["BF16"] = reference["results"]["BF16"]
    for label in ("BF16", *filter(None, args.types.split(","))):
        if label in results and "perplexity" in results[label]:
            continue
        model = args.source if label == "BF16" else artifacts / f"{label}.gguf"
        quant_seconds = None
        print(f"GGUF {label}", flush=True)
        try:
            if not model.is_file():
                temporary = model.with_suffix(".gguf.partial")
                imatrix = ["--imatrix", str(args.imatrix)] if args.imatrix else []
                retain = ["--tensor-type", r"^blk[.]32[.]=bf16"] if args.retain_mtp else []
                started = perf_counter()
                try:
                    with (args.output.parent / f"{log_prefix}-{label}-quantize.log").open("w", encoding="utf-8") as log:
                        subprocess.run([args.bin.resolve() / "llama-quantize.exe", *imatrix, *retain, args.source,
                                        temporary, label, "8"], stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    temporary.unlink(missing_ok=True)
                    raise
                quant_seconds = perf_counter() - started
                temporary.replace(model)
            item = {"storage": inventory(model), "quantization_seconds": quant_seconds, "perplexity": {}}
            for corpus in corpora:
                log = args.output.parent / f"{log_prefix}-{label}-{corpus}.log"
                item["perplexity"][corpus] = score(args.scorer.resolve(), args.bin.resolve(), model.resolve(),
                                                    work / f"{corpus}.tokens", log, args.layers)
                print(f"{label} {corpus} {item['perplexity'][corpus]['perplexity']:.3f}", flush=True)
            if label != "BF16" and "perplexity" in results.get("BF16", {}):
                item["vs_gguf_bf16"] = {corpus: paired_ppl(results["BF16"]["perplexity"][corpus],
                                                           item["perplexity"][corpus], 1000, 1729) for corpus in corpora}
            results[label] = item
        except (subprocess.CalledProcessError, ValueError) as error:
            results[label] = {"failure": str(error)}
            print(f"{label}: {error}", flush=True)
        write_json(args.output, {"protocol": protocol, "results": results})


if __name__ == "__main__":
    main()
