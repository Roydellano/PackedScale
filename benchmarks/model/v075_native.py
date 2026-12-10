"""Evaluate matched token windows and benchmark prompts with llama.cpp."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from .data import cached_windows
from .source import REVISION


def call(scorer, libraries, archive, lines, mode):
    with tempfile.TemporaryDirectory(prefix=".gguf-input-", dir=".cache") as temp:
        fixture = Path(temp) / "tokens.txt"
        fixture.write_text("".join(lines), encoding="ascii")
        output = subprocess.run([str(scorer.resolve()), str(libraries.resolve()), str(archive.resolve()),
                                 str(fixture.resolve()), "99", mode], capture_output=True, text=True, check=False)
        if output.returncode:
            raise RuntimeError(output.stderr[-2500:])
        rows = output.stdout.splitlines()
        if len(rows) != len(lines):
            raise ValueError("native result count differs from requested score rows")
        return rows


def native_mmlu(args, path):
    import lm_eval
    from lm_eval.api.model import TemplateLM
    from lm_eval.models.utils import handle_stop_sequences, normalize_gen_kwargs, postprocess_generated_text
    from transformers import AutoConfig, AutoTokenizer

    class MultipleChoiceLM(TemplateLM):
        def __init__(self):
            super().__init__()
            self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
            self.stop_id = AutoConfig.from_pretrained(args.tokenizer).get_text_config().eos_token_id

        @property
        def eot_token_id(self):
            return self.tokenizer.eos_token_id

        @property
        def tokenizer_name(self):
            return "Qwen3.5-4B-Base"

        def tok_encode(self, string, add_special_tokens=None, **kwargs):
            return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens), **kwargs)

        def _loglikelihood_tokens(self, requests, **kwargs):
            outputs = [None] * len(requests)
            choices = defaultdict(list)
            extensions = []
            for i, (_, context, continuation) in enumerate(requests):
                if len(continuation) == 1:
                    choices[tuple(context[-2048:])].append((i, continuation[0]))
                else:
                    extensions.append((i, len(continuation), (context+continuation)[-2049:]))
            if choices:
                lines = [" ".join(map(str, [len(options), *(c for _, c in options), *context])) + "\n"
                         for context, options in choices.items()]
                scored = call(args.scorer, args.libraries, path, lines, "choices")
                for options, line in zip(choices.values(), scored, strict=True):
                    for (i, _), score in zip(options, line.split(), strict=True):
                        log_prob, greedy = score.split(",")
                        outputs[i] = (float(log_prob), bool(int(greedy)))
            if extensions:
                lines = [" ".join(map(str, [n, *context])) + "\n" for _, n, context in extensions]
                for (i, n, _), row in zip(extensions, call(args.scorer, args.libraries, path, lines, "tail"), strict=True):
                    loss, length = row.split(",")
                    if int(length) != n:
                        raise ValueError("native scorer returned a different tail length")
                    outputs[i] = (-float(loss), False)
            return outputs

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("use the matched native token-window evaluator")

        def generate_until(self, requests):
            lines, stops = [], []
            eos = self.tokenizer.decode(self.stop_id, skip_special_tokens=False)
            for request in requests:
                prompt, parameters = request.args
                kwargs = normalize_gen_kwargs(parameters, args.generation_max_tokens)
                if kwargs.get("do_sample"):
                    raise ValueError("the native adapter supports greedy generation")
                maximum = kwargs["max_gen_toks"]
                if not 1 <= maximum < 2048:
                    raise ValueError("invalid native generation length")
                context = self.tok_encode(prompt)[-(2048-maximum):] or [self.eot_token_id]
                lines.append(" ".join(map(str, [maximum, self.stop_id, *context])) + "\n")
                stops.append(handle_stop_sequences(kwargs.get("until"), eos))
            output = call(args.scorer, args.libraries, path, lines, "generate")
            return [postprocess_generated_text(self.tokenizer.decode(list(map(int, row.split())),
                                                                     skip_special_tokens=True), stop, None)
                    for row, stop in zip(output, stops, strict=True)]

    harness = MultipleChoiceLM()
    selected = args.tasks.split(",")
    regular = [task for task in selected if task != "humaneval"]
    data = lm_eval.simple_evaluate(
        model=harness, tasks=regular, limit=args.limit, log_samples=True,
        gen_kwargs={"max_gen_toks": args.generation_max_tokens}, random_seed=1729, numpy_random_seed=1729,
        torch_random_seed=1729, fewshot_random_seed=1729) if regular else {"results": {}, "samples": {}}
    if "humaneval" in selected:
        from .humaneval import evaluate

        data["results"]["humaneval"] = evaluate(harness, args)
    return {"results": data["results"], "samples": {
        task: {f"{item['doc_id']}:{item['filter']}": {
            "prompt_hash": item["prompt_hash"], "requests": len(item["arguments"]),
            **{f"{key},{item['filter']}": item[key] for key in ("acc", "acc_norm", "exact_match") if key in item},
        } for item in records} for task, records in data["samples"].items()}}


def native_long(args, path):
    base = cached_windows(args.windows, "wikitext2", REVISION, 4096, 4)
    lengths = (512, 1024, 2048, 4096)
    lines = ["128 " + " ".join(map(str, source[-length-1:])) + "\n"
             for length in lengths for source in base]
    scores = call(args.scorer, args.libraries, path, lines, "tail")
    raw = np.array([[float(loss), int(size)] for loss, size in (row.split(",") for row in scores)])
    boot = np.random.default_rng(1729).integers(4, size=(1000, 4))
    records = {}
    for length, windows in zip(lengths, np.split(raw, 4), strict=True):
        records[length] = {"perplexity": float(np.exp(windows[:, 0].sum()/windows[:, 1].sum())),
                           "ci95": np.exp(np.quantile(windows[boot, 0].sum(1)/windows[boot, 1].sum(1),
                                                      [.025, .975])).tolist(),
                           "tokens": int(windows[:, 1].sum()), "window_losses": windows.tolist()}
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tasks", "long"))
    parser.add_argument("--tasks", default="mmlu")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--generation-max-tokens", type=int, default=128)
    parser.add_argument("--humaneval-sandbox", choices=("wsl",), default="wsl")
    parser.add_argument("--wsl-distribution", default="Ubuntu-24.04")
    parser.add_argument("--windows", type=Path, default=Path(".cache/recovery/wikitext2.json"))
    parser.add_argument("--tokenizer", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--scorer", type=Path, default=Path(".cache/v075_gguf_score.exe"))
    parser.add_argument("--libraries", type=Path, default=Path(".cache/llama-b12977-vulkan"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    result = {}
    for path in args.models:
        start = perf_counter()
        print(f"Native {args.stage}: {path.stem}", flush=True)
        measured = native_long(args, path) if args.stage == "long" else native_mmlu(args, path)
        result[path.stem] = {**measured, "seconds": perf_counter()-start}
        write_json(args.output, {"revision": REVISION, "runtime": "llama.cpp b12977 Vulkan",
                                 "stage": args.stage, "results": result})


if __name__ == "__main__":
    main()
