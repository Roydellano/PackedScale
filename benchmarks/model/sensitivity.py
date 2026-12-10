"""Quantize or restore one Qwen component per matched perplexity experiment."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
from time import perf_counter

from benchmarks.metrics import write_json
from src.formats.codec import dequantize, quantize
from .checkpoint import load_model, read_tensor
from .data import cached_windows
from .evaluate import diagnostics, perplexity
from .source import MODEL_ID, REVISION, Snapshot, locate

LAYER = re.compile(r"(model\.language_model\.layers\.(\d+))\.")
EMBEDDING = "model.language_model.embed_tokens.weight"


def components(tensors, mode):
    layers = {}
    entries = {}
    roles = {}
    for name, tensor in tensors.items():
        match = LAYER.match(name)
        if not match or tensor.get_dtype() not in {"BF16", "F16", "F32", "F64"}:
            continue
        if len(tensor.get_shape()) >= 2 or name.endswith((".A_log", ".dt_bias")):
            layers.setdefault(int(match[2]), []).append(name)
            entries[name] = ([name], None)
            role = name.split(".", 4)[-1]
            roles.setdefault(role, []).append(name)
    blocks = {f"layer.{i}": (layers[i], None) for i in sorted(layers)}
    tied = {"tied_embedding_head": ([EMBEDDING], None), "embedding_only": ([EMBEDDING], "embedding"),
            "lm_head_only": ([EMBEDDING], "head")}
    grouped = {f"role.{role}": (names, None) for role, names in roles.items()}
    return {"layers": blocks, "tensors": entries, "roles": grouped, "embedding": tied,
            "all": {**blocks, **tied, **grouped, **entries}}[mode]


@contextmanager
def intervention(model, names, alias, values):
    import torch

    if alias:
        module = model.get_input_embeddings() if alias == "embedding" else model.get_output_embeddings()
        original = module.weight
        module.weight = torch.nn.Parameter(values(names[0]).to(original), requires_grad=False)
        try:
            yield
        finally:
            module.weight = original
        return
    previous = {}
    try:
        with torch.no_grad():
            for name in names:
                parameter = model.get_parameter(name)
                previous[name] = parameter.detach().cpu().clone() if parameter.device.type == "cpu" else parameter.detach().cpu()
                parameter.copy_(values(name))
        yield
    finally:
        with torch.no_grad():
            for name, original in previous.items():
                model.get_parameter(name).copy_(original)


def run(args, snapshot, windows):
    import gc
    import torch

    manifest = json.loads((args.archive / "manifest.json").read_text())
    if manifest["revision"] != args.revision:
        raise ValueError("archive and evaluation revisions differ")
    index = {item["name"]: item for item in manifest["tensors"]}
    output = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "reference": {}, "experiments": {}}
    teacher = None
    with Snapshot(snapshot) as source, (args.archive / "weights.bin").open("rb") as file:
        def original(name):
            return source.tensors[name][...]

        def quantized(name):
            if index[name]["encoding"] != "raw":
                return read_tensor(file, index[name])
            raw = original(name)
            if not args.quantize_recurrent:
                return raw
            encoded = quantize(raw.float().numpy(), "mxt-h2", method="exact")
            return torch.from_numpy(dequantize(encoded, dtype="float32")).to(raw.dtype)

        experiments = components(source.tensors, args.components)
        experiments = {name: spec for name, spec in experiments.items() if re.search(args.match, name)}
        if not experiments:
            raise ValueError("the component selection is empty")
        if args.direction == "reverse":
            reference = load_model(snapshot, args.device)
            _, teacher = diagnostics(reference, windows, args.positions)
            del reference
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        for direction in ("forward", "reverse"):
            if direction == "forward" and args.direction == "reverse":
                continue
            start = perf_counter()
            reverse = direction == "reverse"
            model = load_model(args.archive if reverse else snapshot, args.device, archive=reverse)
            gpu = model.device.type == "cuda"
            if gpu:
                torch.cuda.reset_peak_memory_stats(model.device)
            baseline = perplexity(model, windows)
            scores, traces = diagnostics(model, windows, args.positions, teacher)
            if teacher is None:
                teacher = traces
            output["reference"][direction] = {"perplexity": baseline, "diagnostics": scores}
            output["experiments"][direction] = rows = {}
            for label, (names, alias) in experiments.items():
                if reverse:
                    names = [name for name in names if index[name]["encoding"] != "raw"]
                if not names:
                    rows[label] = {"skipped": "already at source precision"}
                    continue
                with intervention(model, names, alias, original if reverse else quantized):
                    measure = perplexity(model, windows)
                    diagnostics_row, _ = diagnostics(model, windows, args.positions, teacher)
                rows[label] = {"tensors": names, "tie_intervention": alias, "perplexity": measure,
                               "direction_ppl_ratio": measure["perplexity"] / baseline["perplexity"],
                               "diagnostics": diagnostics_row}
                print(f"{direction} {label} PPL {measure['perplexity']:.4g}", flush=True)
                output["reference"][direction].update({"seconds": perf_counter() - start,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(model.device) if gpu else None})
                write_json(args.output, output)
            del model
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
            if args.direction == "forward":
                break
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--window-file", type=Path, required=True)
    parser.add_argument("--corpus", default="wikitext2", choices=("wikitext2", "c4"))
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--positions", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--components", choices=("layers", "tensors", "roles", "embedding", "all"), default="layers")
    parser.add_argument("--match", default=".", help="regular expression applied to component names")
    parser.add_argument("--direction", choices=("forward", "reverse", "both"), default="both")
    parser.add_argument("--quantize-recurrent", action="store_true", help="test a higher-precision-retained recurrent vector in isolation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.length, args.windows, args.positions) < 1:
        parser.error("evaluation sizes must be positive")
    snapshot = locate(args.model, args.revision)
    windows = cached_windows(args.window_file, args.corpus, args.revision, args.length, args.windows)
    write_json(args.output, run(args, snapshot, windows))


if __name__ == "__main__":
    main()
