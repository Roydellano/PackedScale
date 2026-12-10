"""HumanEval pass@1 with generated code confined to a Bubblewrap process."""

import subprocess
import math

STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
DRIVER = "import sys\nexec(compile(sys.stdin.read(), '<humaneval>', 'exec'), {'__name__': '__main__'})\nsys.exit(71)"


def sandbox_command(sandbox, distribution):
    prefix = ["wsl.exe", "-d", distribution, "--"] if sandbox == "wsl" else []
    return prefix + ["bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
                     "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                     "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
                     "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv",
                     "/usr/bin/prlimit", "--as=536870912", "--cpu=3", "--fsize=1048576",
                     "/usr/bin/timeout", "--kill-after=1s", "5s", "/usr/bin/python3", "-I", "-c", DRIVER]


def passes(command, program):
    try:
        completed = subprocess.run(command, input=program.encode("utf-8"), stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=20, check=False)
    except subprocess.TimeoutExpired:
        return False
    return completed.returncode == 71


def prepare(args):
    from datasets import load_dataset

    command = sandbox_command(args.humaneval_sandbox, args.wsl_distribution)
    if not passes(command, "assert True"):
        raise RuntimeError("HumanEval Bubblewrap self-check failed")
    examples = load_dataset("openai/openai_humaneval", split="test", streaming=True)
    if args.limit is not None:
        examples = examples.take(args.limit)
    examples = list(examples)
    if not examples:
        raise ValueError("no HumanEval examples")
    return command, examples


def evaluate(harness, args, prepared=None):
    from lm_eval.api.instance import Instance

    command, examples = prepared if prepared is not None else prepare(args)
    settings = {"until": STOP, "max_gen_toks": args.generation_max_tokens or 1024, "do_sample": False}
    requests = [Instance("generate_until", row, (row["prompt"], settings), i, ("humaneval", i, 1))
                for i, row in enumerate(examples)]
    responses = harness.generate_until(requests)
    scores = {row["task_id"]: passes(command, f"{row['prompt']}{answer}\n{row['test']}\ncheck({row['entry_point']})\n")
              for row, answer in zip(examples, responses, strict=True)}
    p, n = sum(scores.values()) / len(scores), len(scores)
    z = 1.95996398454
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return {"alias": "humaneval", "pass@1,none": p, "wilson_ci95": [max(0., center - margin), min(1., center + margin)],
            "n-samples": len(scores), "individual": scores, "generation_kwargs": settings}
