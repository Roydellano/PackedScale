"""Read a pinned Hugging Face safetensors snapshot without loading a model."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import re

import numpy as np

MODEL_ID = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
MAX_PANEL = 1_048_576


def locate(model=MODEL_ID, revision=REVISION):
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))


def category(name):
    if "embed" in name or "pos_embed" in name:
        return "embedding"
    if "lm_head" in name:
        return "output"
    if name.startswith("mtp."):
        return "multi-token-prediction"
    if ".visual." in name:
        return "vision"
    if ".linear_attn." in name:
        return "linear-attention"
    if ".self_attn." in name:
        return "full-attention"
    if ".mlp." in name:
        return "mlp"
    return "other"


def layer_index(name):
    match = re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.", name)
    return int(match.group(1)) if match else None


class Snapshot:
    def __init__(self, path):
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.stack = ExitStack()

    def __enter__(self):
        from safetensors import safe_open

        index = self.path / "model.safetensors.index.json"
        try:
            if index.is_file():
                files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                readers = {f: self.stack.enter_context(safe_open(self.path / f, framework="pt", device="cpu"))
                           for f in sorted(set(files.values()))}
                self.tensors = {name: readers[file].get_slice(name) for name, file in files.items()}
            else:
                reader = self.stack.enter_context(safe_open(self.path / "model.safetensors", framework="pt", device="cpu"))
                self.tensors = {name: reader.get_slice(name) for name in reader.keys()}
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


def is_weight(tensor):
    return len(tensor.get_shape()) >= 2 and tensor.get_dtype() in {"BF16", "F16", "F32", "F64"}


def panels(tensor, panel_size=MAX_PANEL, row_alignment=8):
    rows, *shape = tensor.get_shape()
    width = math.prod(shape)
    step = panel_size // width // row_alignment * row_alignment
    step = step or (1 if row_alignment == 8 else row_alignment)
    for start in range(0, rows, step):
        yield tensor[start:start + step].float().numpy().reshape(-1, width)


def sample(tensor, count):
    rows, *shape = tensor.get_shape()
    width = math.prod(shape)
    ids = np.linspace(0, rows - 1, num=min(count, rows), dtype=int)
    return np.stack([tensor[int(i):int(i) + 1].float().numpy().reshape(width) for i in ids])
