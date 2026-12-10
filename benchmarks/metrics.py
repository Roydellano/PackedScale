"""Additive reconstruction metrics shared by benchmark runners."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass
class Reconstruction:
    count: int = 0
    error: float = 0.0
    absolute: float = 0.0
    signal: float = 0.0
    output_energy: float = 0.0
    inner: float = 0.0
    zeros: int = 0

    def update(self, original, decoded):
        x = np.asarray(original, dtype=np.float64).ravel()
        y = np.asarray(decoded, dtype=np.float64).ravel()
        delta = x - y
        self.count += len(x)
        self.error += float(np.einsum("i,i->", delta, delta))
        self.absolute += float(np.abs(delta).sum())
        self.signal += float(np.einsum("i,i->", x, x))
        self.output_energy += float(np.einsum("i,i->", y, y))
        self.inner += float(np.einsum("i,i->", x, y))
        self.zeros += int((y == 0).sum())

    def merge(self, other):
        for key, value in vars(other).items():
            setattr(self, key, getattr(self, key) + value)

    def summary(self):
        return {
            "weights": self.count,
            "mse": self.error / self.count,
            "nmse": self.error / self.signal if self.signal else None,
            "mae": self.absolute / self.count,
            "sqnr_db": 10 * math.log10(self.signal / self.error) if self.signal and self.error else None,
            "cosine": self.inner / math.sqrt(self.signal * self.output_energy)
            if self.signal and self.output_energy else None,
            "sparsity": self.zeros / self.count,
        }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
