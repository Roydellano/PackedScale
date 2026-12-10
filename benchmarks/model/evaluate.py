"""Evaluate BF16 and packed weight-only checkpoints with the same protocol."""

import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
from time import perf_counter

from benchmarks.metrics import write_json
from src.calibration.diagonal import decoder
from .checkpoint import load_model, storage_report
from .data import EVALUATION, cached_windows, text_windows
from .source import MODEL_ID, REVISION, Snapshot, locate

TASKS = ("mmlu", "arc_challenge", "hellaswag", "gsm8k", "humaneval")


def perplexity(model, windows, *, bootstrap=0, seed=1729, score_tail=None):
    import torch
    import torch.nn.functional as F

    nll = 0.
    tokens = sequences = 0
    losses = []
    base = decoder(model)
    head = model.get_output_embeddings()
    with torch.inference_mode():
        for window in windows:
            ids = torch.as_tensor(window, device=model.device, dtype=torch.long)
            states = base(input_ids=ids[None, :-1], use_cache=False, return_dict=True).last_hidden_state[0]
            start_token = 0 if score_tail is None else max(0, len(states) - score_tail)
            window_loss = 0.
            for start in range(start_token, len(states), 32):
                logits = head(states[start:start + 32]).float()
                window_loss += F.cross_entropy(logits, ids[start + 1:start + 1 + len(logits)], reduction="sum").item()
            nll += window_loss
            tokens += len(states) - start_token
            sequences += 1
            losses.append([window_loss, len(states) - start_token])
    if not tokens:
        raise ValueError("no evaluation tokens")
    result = {"perplexity": math.exp(nll / tokens), "mean_nll": nll / tokens, "tokens": tokens, "windows": sequences}
    if bootstrap:
        import numpy as np

        result["window_losses"] = losses
        if len(losses) > 1:
            values = np.array(losses)
            draws = np.random.default_rng(seed).integers(len(values), size=(bootstrap, len(values)))
            totals = values[draws].sum(axis=1)
            result["window_bootstrap_ppl_ci95"] = np.exp(np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])).tolist()
    return result


def greedy_continuations(model, windows, tokens):
    import torch

    continuations = []
    with torch.inference_mode():
        for window in windows:
            prompt = torch.as_tensor(window[:-1], device=model.device, dtype=torch.long)[None]
            output = model.generate(prompt, do_sample=False, max_new_tokens=tokens, use_cache=True)
            continuations.append(output[0, prompt.shape[1]:].cpu().tolist())
    return continuations


def generation_agreement(generated, reference):
    import itertools

    total = sum(max(len(a), len(b)) for a, b in zip(reference, generated, strict=True))
    equal = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(reference, generated))
    prefixes = [sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], zip(a, b)))
                for a, b in zip(reference, generated)]
    return {"greedy_position_agreement": equal / total if total else None, "common_prefix_lengths": prefixes,
            "generated_token_ids": generated}


def _trace(model, ids, limit):
    import torch

    layers = {}

    def hook(name):
        def collect(module, inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            layers[name] = tensor[0, -limit:].float().cpu()
        return collect

    base = decoder(model)
    with ExitStack() as handles, torch.inference_mode():
        for i, layer in enumerate(base.layers):
            handle = layer.register_forward_hook(hook(str(i)))
            handles.callback(handle.remove)
        tokens = torch.as_tensor(ids[:-1], device=model.device, dtype=torch.long)[None]
        states = base(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
        logits = model.get_output_embeddings()(states[0, -limit:]).float().cpu()
    return logits, layers


def diagnostics(model, windows, positions, reference=None):
    import torch

    n = matches1 = matches5 = 0
    kl = 0.
    layers = {}
    channel_errors = {}
    traces = []
    for i, window in enumerate(windows):
        logits, layer_states = _trace(model, window, positions)
        if reference is None:
            traces.append((logits, layer_states))
            expected, teacher_layers = logits, layer_states
            kl += 0.
        else:
            expected, teacher_layers = reference[i]
            baseline = torch.log_softmax(expected, dim=-1)
            candidate = torch.log_softmax(logits, dim=-1)
            kl += (baseline.exp() * (baseline - candidate)).sum(dtype=torch.float64).item()
        teacher_top = expected.topk(5, dim=-1).indices
        candidate_top = logits.topk(5, dim=-1).indices
        n += len(logits)
        matches1 += (teacher_top[:, 0] == candidate_top[:, 0]).sum().item()
        matches5 += (teacher_top[:, :, None] == candidate_top[:, None, :]).any(dim=-1).sum().item()
        for key, value in layer_states.items():
            original = teacher_layers[key]
            delta = value - original
            signed = delta.sum(0, dtype=torch.float64)
            channel_errors[key] = channel_errors[key] + signed if key in channel_errors else signed
            error, energy, values, reconstructed, inner = layers.setdefault(key, [0., 0., 0, 0., 0.])
            layers[key] = [error + delta.square().sum().item(),
                           energy + original.square().sum().item(), values + value.numel(),
                           reconstructed + value.square().sum().item(), inner + (original * value).sum().item()]
    metrics = {"positions": n, "kl_bf16_to_candidate": max(0., kl / n), "top1_agreement": matches1 / n,
               "mean_top5_overlap": matches5 / (5 * n),
               "layers": {key: {"mse": error / count, "nmse": error / energy if energy else None,
                                "cosine": max(-1., min(1., inner / math.sqrt(energy * actual))) if energy and actual else None,
                                "relative_norm_error": abs(math.sqrt(actual / energy) - 1) if energy else None}
                          for key, (error, energy, count, actual, inner) in layers.items()}}
    for key, (_, energy, count, _, _) in layers.items():
        channels = channel_errors[key]
        if energy:
            normalized = channels * (len(channels)/count) / math.sqrt(energy/count)
            metrics["layers"][key].update(signed_error_over_rms=normalized.mean().item(),
                                          channel_bias_over_rms=normalized.square().mean().sqrt().item())
    return metrics, traces


def run_tasks(model, tokenizer, args, tasks, human_eval=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import handle_non_serializable

    harness = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=args.batch_size,
                   max_length=args.length, add_bos_token=False, logits_cache=args.task_logits_cache)
    gen_kwargs = {"max_gen_toks": args.generation_max_tokens} if args.generation_max_tokens else None
    sandboxed = args.humaneval_sandbox and "humaneval" in tasks
    harness_tasks = [task for task in tasks if not (sandboxed and task == "humaneval")]
    report = {"results": {}}
    if harness_tasks:
        result = lm_eval.simple_evaluate(model=harness, tasks=harness_tasks, log_samples=args.task_item_scores, limit=args.limit,
                                         gen_kwargs=gen_kwargs, random_seed=args.seed, numpy_random_seed=args.seed,
                                         torch_random_seed=args.seed, fewshot_random_seed=args.seed,
                                         confirm_run_unsafe_code="humaneval" in harness_tasks)
        report.update({key: result[key] for key in ("results", "configs", "versions", "n-shot", "n-samples")
                       if key in result})
        if args.task_item_scores:
            report["item_scores"] = {task: {f"{item['doc_id']}:{item['filter']}": {
                **{f"{metric},{item['filter']}": item[metric] for metric in ("acc", "acc_norm", "exact_match") if metric in item},
                "requests": len(item["arguments"]),
                "prompt_hash": item["prompt_hash"],
            } for item in items} for task, items in result["samples"].items()}
    if sandboxed:
        from .humaneval import evaluate

        report["results"]["humaneval"] = evaluate(harness, args, human_eval)

    def encode(value):
        if hasattr(value, "__qualname__") and hasattr(value, "__module__"):
            return f"{value.__module__}.{value.__qualname__}"
        return handle_non_serializable(value)

    return json.loads(json.dumps(report, default=encode, allow_nan=False))


def bf16_storage(snapshot, model):
    with Snapshot(snapshot) as source:
        parameters = sum(math.prod(t.get_shape()) for t in source.tensors.values())
        omissions = sorted(source.tensors.keys() - model.state_dict().keys())
    count = sum(p.stat().st_size for p in snapshot.iterdir() if p.is_file())
    return {"bytes": count, "bpw": 8 * count / parameters, "parameters": parameters, "coverage": 0.}, omissions


def retention(record, reference):
    ratios = {}
    reference_tasks = reference.get("tasks", {}).get("results", {})
    for task, metrics in record.get("tasks", {}).get("results", {}).items():
        for key, value in metrics.items():
            original = reference_tasks.get(task, {}).get(key)
            if (key.split(",")[0] in {"acc", "acc_norm", "exact_match", "pass@1"}
                    and isinstance(value, (int, float)) and isinstance(original, (int, float)) and original):
                ratios.setdefault(task, {})[key] = value / original
    return {"task_retention": ratios, "perplexity_ratio": {
        key: result["perplexity"] / reference["perplexity"][key]["perplexity"]
        for key, result in record["perplexity"].items()}}


def main():
    import torch
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--ppl-length", type=int, help="perplexity window length, defaults to --length")
    parser.add_argument("--c4-windows", type=int, default=128)
    parser.add_argument("--wiki-windows", type=int)
    parser.add_argument("--window-dir", type=Path, help="load pre-tokenized corpora from prepare")
    parser.add_argument("--perplexity", default="wikitext2,c4", help="comma-separated corpus names, or empty")
    parser.add_argument("--diagnostic-windows", type=int, default=4)
    parser.add_argument("--diagnostic-length", type=int, default=128)
    parser.add_argument("--diagnostic-positions", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=0, help="perplexity window bootstrap replicates")
    parser.add_argument("--long-lengths", type=int, nargs="*", default=[])
    parser.add_argument("--long-windows", type=int, default=4)
    parser.add_argument("--long-tail", type=int, default=128, help="score identical suffix targets at each context length")
    parser.add_argument("--generation-tokens", type=int, default=0, help="greedy continuation consistency test")
    parser.add_argument("--tasks", default=",".join(TASKS), help="comma-separated lm-eval tasks, or empty")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--task-logits-cache", action="store_true",
                        help="reuse results for multiple-choice options that have identical logit prefixes")
    parser.add_argument("--task-item-scores", action="store_true", help="retain numeric per-item scores and IDs")
    parser.add_argument("--limit", type=int, help="examples per lm-eval task for smoke runs")
    parser.add_argument("--generation-max-tokens", type=int, help="override generation limits for smoke runs")
    parser.add_argument("--humaneval-sandbox", choices=("bubblewrap", "wsl"))
    parser.add_argument("--wsl-distribution", default="Ubuntu-24.04")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path("results/model/quality.json"))
    parser.add_argument("--resume", action="store_true", help="append missing formats to an identical run")
    args = parser.parse_args()
    tasks = [task for task in args.tasks.split(",") if task]
    corpora = [name for name in args.perplexity.split(",") if name]
    if any(name not in EVALUATION for name in corpora):
        parser.error("unknown perplexity corpus")
    if "humaneval" in tasks and not args.humaneval_sandbox and os.environ.get("HF_ALLOW_CODE_EVAL") != "1":
        parser.error("HumanEval requires --humaneval-sandbox or an isolated environment with HF_ALLOW_CODE_EVAL=1")
    if min(args.length, args.c4_windows, args.diagnostic_length, args.diagnostic_positions, args.batch_size) < 1:
        parser.error("lengths and batch sizes must be positive")
    if args.diagnostic_windows < 0 or (args.wiki_windows is not None and args.wiki_windows < 1):
        parser.error("invalid evaluation window count")
    if args.ppl_length is None:
        args.ppl_length = args.length
    if args.ppl_length < 1 or (args.generation_max_tokens is not None
                              and not 0 < args.generation_max_tokens < args.length):
        parser.error("invalid perplexity window length or generation budget")
    if args.limit is not None and args.limit < 1:
        parser.error("evaluation sample limit must be positive")
    if (min(args.bootstrap, args.generation_tokens) < 0 or min(args.long_tail, args.long_windows) < 1
            or any(n < args.long_tail for n in args.long_lengths)):
        parser.error("invalid validation settings")
    standard_budget = max((1024 if task == "humaneval" else 256 if task == "gsm8k" else 0 for task in tasks), default=0)
    if (args.generation_max_tokens or standard_budget) >= args.length:
        parser.error("the generation budget must be smaller than the evaluation context length")
    snapshot = locate(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    source_config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    archives = {}
    for spec in args.archive:
        label, sep, directory = spec.partition("=")
        if not (label and sep and directory) or label == "bf16" or label in archives:
            parser.error("expected unique LABEL=PATH arguments with bf16 reserved for the reference")
        path = Path(directory)
        if not (path / "manifest.json").is_file():
            parser.error(f"archive missing manifest: {path}")
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if manifest["revision"] != args.revision or config != source_config:
            parser.error(f"archive does not match the reference checkpoint configuration and revision: {path}")
        archives[label] = path
    def windows_for(corpus, length, limit, tail=False):
        if args.window_dir:
            return cached_windows(args.window_dir / f"{corpus}.json", corpus, args.revision, length, limit)
        return list(text_windows(tokenizer, EVALUATION[corpus], length, limit=limit, tail=tail))

    diagnostic_windows = []
    if args.diagnostic_windows:
        diagnostic_windows = windows_for("wikitext2", args.diagnostic_length, args.diagnostic_windows)
    ppl_windows = {corpus: windows_for(corpus, args.ppl_length, args.c4_windows if corpus == "c4" else args.wiki_windows,
                                     tail=corpus == "wikitext2") for corpus in corpora}
    long_context = {}
    if args.long_lengths:
        common = windows_for("wikitext2", max(args.long_lengths), args.long_windows)
        long_context = {n: [window[-n - 1:] for window in common] for n in args.long_lengths}
    protocol = {**vars(args), "output": str(args.output), "window_dir": str(args.window_dir) if args.window_dir else None,
                "corpora": {name: EVALUATION[name] for name in corpora},
                "torch": torch.__version__, "attention": "sdpa", "runtime_weight_dtype": "bfloat16",
                "perplexity_separator": "eos", "top5_definition": "mean_fraction_of_bf16_top5_present"}
    results = {}
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        old_protocol = {"window_dir": None, "bootstrap": 0, "long_lengths": [], "long_windows": 4, "long_tail": 128,
                        "generation_tokens": 0, "task_logits_cache": False, "task_item_scores": False, **previous["protocol"]}
        current = json.loads(json.dumps(protocol))
        skip = {"archive", "output", "resume"}
        if ({k: v for k, v in old_protocol.items() if k not in skip}
                != {k: v for k, v in current.items() if k not in skip}):
            parser.error("resume requires the same evaluation protocol")
        if not set(old_protocol["archive"]).issubset(args.archive):
            parser.error("resume requires the original archives to be included")
        results = previous["results"]
    remaining = set(archives).union({"bf16"}) - results.keys()
    human_eval = None
    if remaining and args.humaneval_sandbox and "humaneval" in tasks:
        from .humaneval import prepare

        human_eval = prepare(args)
    teacher = None
    reference_generation = results.get("bf16", {}).get("generation", {}).get("generated_token_ids")
    for name, location in {"bf16": snapshot, **archives}.items():
        reuse = name in results
        if reuse and (name != "bf16" or not remaining or not diagnostic_windows):
            continue
        begin = perf_counter()
        print(f"Evaluating {name}", flush=True)
        model = load_model(location, args.device, archive=name != "bf16")
        on_gpu = model.device.type == "cuda"
        if reuse:
            _, teacher = diagnostics(model, diagnostic_windows, args.diagnostic_positions)
            del model
            gc.collect()
            if on_gpu:
                torch.cuda.empty_cache()
            continue
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(model.device)
        if name == "bf16":
            storage, omissions = bf16_storage(snapshot, model)
        else:
            storage, omissions = storage_report(location), model.archive_runtime_omissions
        record = {"storage": storage, "runtime_omissions": omissions, "perplexity": {}}
        for corpus, windows in ppl_windows.items():
            record["perplexity"][corpus] = perplexity(model, windows, bootstrap=args.bootstrap, seed=args.seed)
            print(f"{name} {corpus}: {record['perplexity'][corpus]['perplexity']:.4g} perplexity", flush=True)
        if diagnostic_windows:
            record["diagnostics"], traces = diagnostics(model, diagnostic_windows, args.diagnostic_positions, teacher)
            if teacher is None:
                teacher = traces
        if long_context:
            record["long_context"] = {n: perplexity(model, windows, bootstrap=args.bootstrap, seed=args.seed,
                                                    score_tail=args.long_tail)
                                      for n, windows in long_context.items()}
        if args.generation_tokens:
            generation_windows = diagnostic_windows or windows_for("wikitext2", args.diagnostic_length, 4)
            generated = greedy_continuations(model, generation_windows, args.generation_tokens)
            if reference_generation is None:
                reference_generation = generated
            record["generation"] = generation_agreement(generated, reference_generation)
        if tasks:
            print(f"{name}: running {', '.join(tasks)}", flush=True)
            record["tasks"] = run_tasks(model, tokenizer, args, tasks, human_eval)
        if on_gpu:
            torch.cuda.synchronize(model.device)
            record["peak_inference_allocated_bytes"] = torch.cuda.max_memory_allocated(model.device)
            record["peak_inference_reserved_bytes"] = torch.cuda.max_memory_reserved(model.device)
        else:
            record["peak_inference_allocated_bytes"] = None
            record["peak_inference_reserved_bytes"] = None
        record["wall_seconds"] = perf_counter() - begin
        results[name] = record
        record["vs_bf16"] = retention(record, results["bf16"])
        if "mxfp4" in results:
            for completed in results.values():
                completed["vs_mxfp4"] = retention(completed, results["mxfp4"])
        write_json(args.output, {"protocol": protocol, "results": results})
        del model
        gc.collect()
        if on_gpu:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
