"""Compose tensor-homogeneous archives and allocate precision under a byte budget."""

from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize
from .checkpoint import ASSETS, storage_report
from .repack_scalar import copy_bytes
from .source import category, layer_index


DICTIONARIES = {"scalar_table": "scalar-codebooks.bin", "vector_table": "codebooks.bin"}


def active(name):
    return not (".visual." in name or name.startswith("mtp."))


def component(name):
    if ".mlp." in name:
        return name.rsplit(".", 2)[1]
    return category(name)


class Inventory:
    def __init__(self, archives):
        self.paths = {name: Path(path) for name, path in archives.items()}
        self.manifests = {
            name: json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            for name, path in self.paths.items()
        }
        self.base = next(iter(self.paths))
        self.reference = self.manifests[self.base]
        signature = {e["name"]: (e["shape"], e["dtype"]) for e in self.reference["tensors"]}
        config = (self.paths[self.base] / "config.json").read_bytes()
        self.entries = {}
        self.books = {}
        for name, manifest in self.manifests.items():
            self.entries[name] = {e["name"]: e for e in manifest["tensors"]}
            if (manifest["revision"] != self.reference["revision"]
                    or {n: (e["shape"], e["dtype"]) for n, e in self.entries[name].items()} != signature
                    or (self.paths[name] / "config.json").read_bytes() != config):
                raise ValueError(f"incompatible source inventory for {name}")
            for file in DICTIONARIES.values():
                path = self.paths[name] / file
                self.books[name, file] = path.read_bytes() if path.is_file() else b""

    def dictionary(self, label, key, ref):
        data = self.books[label, DICTIONARIES[key]]
        offset, length = ref["offset"], ref["bytes"]
        if offset < 0 or length < 1 or offset + length > len(data):
            raise ValueError("invalid dictionary range")
        return data[offset:offset+length]

    def compose(self, assignment, destination, *, objective="tensor-mixed-precision", budget=None):
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        if set(assignment) != self.entries[self.base].keys():
            raise ValueError("allocation must select one tier per tensor")
        start = perf_counter()
        used = {}
        sidecars = {file: bytearray() for file in DICTIONARIES.values()}
        tensors, payload, covered, text_bytes = [], 0, 0, 0
        for name, old in self.entries[self.base].items():
            label = assignment[name]
            selected = self.entries[label][name]
            entry = {**selected, "offset": payload, "tier": label}
            for key, file in DICTIONARIES.items():
                if key not in entry:
                    continue
                block = self.dictionary(label, key, entry[key])
                if (file, block) not in used:
                    used[file, block] = {"offset": len(sidecars[file]), "bytes": len(block)}
                    sidecars[file].extend(block)
                entry[key] = used[file, block]
            tensors.append(entry)
            payload += entry["bytes"]
            if entry["encoding"] != "raw":
                covered += math.prod(old["shape"])
            if active(name):
                text_bytes += entry["bytes"]
        assets = sum((self.paths[self.base] / n).stat().st_size for n in ASSETS
                     if (self.paths[self.base] / n).is_file())
        total = self.reference["parameter_count"]
        manifest = {"version": 1, "format": "mx-da", "granularity": "tensor",
                    "source": self.reference["source"], "revision": self.reference["revision"],
                    "objective": objective, "parameter_count": total, "quantized_parameters": covered,
                    "quantized_coverage": covered / total, "payload_bytes": payload,
                    "payload_bpw": 8 * payload / total, "active_text_payload_bytes": text_bytes,
                    "sidecar_bytes": sum(map(len, sidecars.values())),
                    "tiers": {k: str(v) for k, v in self.paths.items()}, "tensors": tensors}
        expected = payload + assets + manifest["sidecar_bytes"] + len(
            (json.dumps(manifest, indent=2, allow_nan=False) + "\n").replace("\n", os.linesep).encode("utf-8"))
        if budget is not None and expected > budget:
            raise ValueError(f"serialized allocation requires {expected} bytes, above {budget}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".mxda-", dir=destination.parent) as temp, ExitStack() as handles:
            stage = Path(temp) / "archive"
            stage.mkdir()
            for name in ASSETS:
                asset = self.paths[self.base] / name
                if asset.is_file():
                    shutil.copyfile(asset, stage / name)
            files = {k: handles.enter_context((self.paths[k] / "weights.bin").open("rb"))
                     for k in set(assignment.values())}
            with (stage / "weights.bin").open("wb") as target:
                for item in tensors:
                    label, name = item["tier"], item["name"]
                    source = files[label]
                    source.seek(self.entries[label][name]["offset"])
                    copy_bytes(source, target, item["bytes"])
            for file, data in sidecars.items():
                if data:
                    (stage / file).write_bytes(data)
            write_json(stage / "manifest.json", manifest)
            if sum(path.stat().st_size for path in stage.iterdir()) != expected:
                raise ValueError("archive storage differs from planned bytes")
            stage.rename(destination)
        return {**storage_report(destination), "active_text_payload_bytes": text_bytes,
                "seconds": perf_counter()-start, "objective": objective}


def score(inventory, source, diagonals):
    """Sample physically serialized rows and use a common calibration diagonal."""
    result = {}
    rng = np.random.default_rng(1729)
    with ExitStack() as stack:
        files = {k: stack.enter_context((p / "weights.bin").open("rb")) for k, p in inventory.paths.items()}
        for name, entry in inventory.entries[inventory.base].items():
            options = {}
            height = entry["shape"][0] if entry["shape"] else 1
            width = math.prod(entry["shape"][1:])
            for label, other in inventory.entries.items():
                item = other[name]
                options[label] = {"bytes": item["bytes"]}
                if item["encoding"] == "raw":
                    options[label].update(mse=0., weighted_nmse=0., signed_error=0., channel_bias=0.)
            if len([opt for opt in options.values() if "mse" in opt]) == len(options):
                result[name] = options
                continue
            decoded = {}
            for label, file in files.items():
                item = inventory.entries[label][name]
                if item["encoding"] == "raw":
                    continue
                file.seek(item["offset"])
                packet = Encoded.from_bytes(file.read(item["parts"][0]))
                extras = {}
                for field, param in (("vector_table", "vectors"), ("scalar_table", "alphabet")):
                    if field in item:
                        extras[param] = inventory.dictionary(label, field, item[field])
                decoded[label] = replace(packet, **extras)
            height = min(p.shape[0] for p in decoded.values())
            rows = np.sort(rng.choice(height, min(height, 8), replace=False))
            raw = source.tensors[name]
            x = np.stack([raw[int(i):int(i)+1].float().numpy().reshape(width) for i in rows]).astype(np.float64)
            w = diagonals.get(name, np.ones(width))
            energy = max(float(np.sum(x*x*w)), 1e-30)
            rms = max(float(np.mean(x*x)**.5), 1e-15)
            for label, packet in decoded.items():
                delta = dequantize(packet, dtype=np.float32)[rows] - x
                options[label].update(mse=float(np.mean(delta**2)), weighted_nmse=float(np.sum(delta**2*w)/energy),
                                      signed_error=float(delta.mean()/rms),
                                      channel_bias=float(np.sqrt(np.mean(delta.mean(1)**2))/rms))
            result[name] = options
    return result


def allocate(scores, budget, *, granularity, objective, importance=None, cost_weight=0., seed=1729):
    """Lagrangian multiple-choice optimization followed by feasible gain-per-byte upgrades."""
    rng = np.random.default_rng(seed)
    importance = importance or {}
    bins = {}
    for name in scores:
        if granularity == "family":
            group = component(name)
        elif granularity == "layer":
            index = layer_index(name)
            group = (index, active(name)) if index is not None else component(name)
        elif granularity == "tensor":
            group = name
        else:
            raise ValueError("expected family, layer, or tensor granularity")
        bins.setdefault(group, []).append(name)
    groups = []
    for members in bins.values():
        labels = tuple(scores[members[0]])
        candidates = []
        for label in labels:
            items = [scores[n][label] for n in members]
            size = sum(v["bytes"] for v in items)
            if objective == "random":
                loss = float(rng.random()) * len(members)
            elif objective == "equal":
                loss = -math.log2(size + 1) * len(members)
            else:
                loss = sum(importance.get(n, 1.) * (scores[n][label][objective]
                           + cost_weight * scores[n][label].get("execution_cost", 0.)) for n in members)
            candidates.append((size, loss, label))
        frontier = []
        for option in sorted(candidates):
            if not frontier or option[1] < frontier[-1][1]:
                frontier.append(option)
        groups.append((members, frontier))
    minimum = sum(options[0][0] for _, options in groups)
    if minimum > budget:
        raise ValueError(f"minimum payload {minimum} exceeds budget {budget}")

    def choose(multiplier):
        return [min(range(len(opts)), key=lambda i: (opts[i][1] + multiplier * opts[i][0], opts[i][0]))
                for _, opts in groups]

    def size(indices):
        return sum(opts[i][0] for i, (_, opts) in zip(indices, groups, strict=True))

    lo, hi = 0., 1.
    while size(choose(hi)) > budget:
        hi *= 2
    for _ in range(54):
        mid = (lo + hi) / 2
        if size(choose(mid)) > budget:
            lo = mid
        else:
            hi = mid
    selected = choose(hi)
    remaining = budget - size(selected)
    while remaining:
        upgrades = []
        for i, (_, opts) in enumerate(groups):
            old = opts[selected[i]]
            for j in range(selected[i] + 1, len(opts)):
                new = opts[j]
                added = new[0] - old[0]
                if 0 < added <= remaining:
                    upgrades.append(((old[1] - new[1]) / added, added, i, j))
        if not upgrades:
            break
        _, added, i, j = max(upgrades)
        selected[i] = j
        remaining -= added
    return {n: opts[i][2] for i, (members, opts) in zip(selected, groups, strict=True) for n in members}
