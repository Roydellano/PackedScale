"""Compare codecs on identical source weights from every checkpoint matrix."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from benchmarks.metrics import Reconstruction, write_json
from src.formats.codec import FORMATS, RATIO_FORMATS, V05_FORMATS, dequantize, infer_global_scale, quantize
from src.formats.scales import RATIOS, SCALE_NAMES
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, layer_index, locate, panels, sample


def select_ratio(x, name, *, device, importance=None, scope="tensor", scale="e4m4", learned=None, group=1,
                 vector_book=None, profile="reference", mode_tile=1, complexity=0.):
    scores = []
    for ratio in RATIOS:
        reconstruction = dequantize(quantize(x, name, scale=scale, ratio=ratio, method="fast",
                                             device=device, importance=importance, learned=learned,
                                             vector_book=vector_book, profile=profile,
                                             mode_tile=mode_tile, complexity=complexity))
        differences = (reconstruction - x) ** 2
        if importance is not None:
            differences *= importance
        scores.append(differences.sum(axis=1))
    scores = np.stack(scores)
    if scope == "channel":
        totals = np.add.reduceat(scores, np.arange(0, len(x), group), axis=1)
        return np.repeat(np.asarray(RATIOS)[totals.argmin(axis=0)], group)[:len(x)]
    return RATIOS[scores.sum(axis=1).argmin()]


def analyze(source, settings):
    configs = {name: (name, settings.scale, None) for name in settings.formats.split(",")}
    for spec in settings.compare_config:
        scale, ratio = spec.split(":")
        configs["mxt-h2@" + spec] = ("mxt-h2", scale, float(ratio))
    aggregate = defaultdict(Reconstruction)
    storage = defaultdict(int)
    by_layer = defaultdict(Reconstruction)
    layer_storage = defaultdict(int)
    records = []
    for i, (key, tensor) in enumerate(source.tensors.items(), 1):
        entry = {"tensor": key, "shape": tensor.get_shape(), "dtype": tensor.get_dtype(),
                 "category": category(key), "layer": layer_index(key)}
        records.append(entry)
        if not is_weight(tensor):
            entry["reason"] = "non-matrix or non-floating-point tensor"
            continue
        sampled = sample(tensor, settings.max_rows or settings.tune_rows)
        tuning = sampled if len(sampled) <= settings.tune_rows else sampled[::math.ceil(len(sampled) / settings.tune_rows)]
        ratio = 2.0 if settings.fixed_ratio else select_ratio(tuning, "mxt-h2", device=settings.device,
                                                             scale=settings.scale)
        maximum = float(np.abs(sampled).max()) if settings.max_rows else max(float(np.abs(x).max()) for x in panels(tensor))
        summarize = {name: Reconstruction() for name in configs}
        nbytes = dict.fromkeys(configs, 0)
        mins, maxs, group_spread, group_count = math.inf, 0., 0., 0
        for x in ([sampled] if settings.max_rows else panels(tensor)):
            magnitude = np.abs(x)
            mins = min(mins, float(magnitude.min()))
            maxs = max(maxs, float(magnitude.max()))
            width = x.shape[1] // 40 * 40
            if width:
                groups = magnitude[:, :width].reshape(-1, 8, 5).astype(np.float64)
                rms = np.sqrt(np.mean(groups ** 2, axis=-1))
                mean = rms.mean(axis=-1)
                group_spread += float(np.divide(rms.std(axis=-1), mean, out=np.zeros_like(mean), where=mean > 0).sum())
                group_count += len(groups)
            for name, (codec, scale, fixed) in configs.items():
                tuned = fixed if fixed is not None else ratio if codec in RATIO_FORMATS else 2.
                encoded = quantize(x, codec, scale=scale, ratio=tuned, device=settings.device, method=settings.method,
                                   global_scale=infer_global_scale(np.array([maximum]), codec))
                summarize[name].update(x, dequantize(encoded))
                nbytes[name] += len(encoded.to_bytes())
        entry.update({"ratio": ratio, "abs_min": mins, "abs_max": maxs,
                      "local_group_rms_cv": group_spread / group_count if group_count else None,
                      "formats": {}})
        if entry["layer"] is not None:
            stream = "vision" if ".visual." in key else "mtp" if key.startswith("mtp.") else "text"
            layer = f"{stream}.{entry['layer']}"
        else:
            layer = entry["category"]
        for name, metrics in summarize.items():
            aggregate[name].merge(metrics)
            storage[name] += nbytes[name]
            by_layer[layer, name].merge(metrics)
            layer_storage[layer, name] += nbytes[name]
            entry["formats"][name] = {**metrics.summary(), "serialized_bytes": nbytes[name],
                                      "serialized_bpw": nbytes[name] * 8 / metrics.count}
        if i % 50 == 0:
            print(f"Inspected {i}/{len(source.tensors)} checkpoint tensors", flush=True)
    layers = {}
    for (layer, name), metrics in by_layer.items():
        layers.setdefault(layer, {})[name] = {**metrics.summary(),
                                             "serialized_bpw": layer_storage[layer, name] * 8 / metrics.count}
    return {"config": source.config, "tensors": records, "layers": layers, "aggregate": {
        name: {**metrics.summary(), "serialized_bytes": storage[name],
               "serialized_bpw": storage[name] * 8 / metrics.count} for name, metrics in aggregate.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--formats", default=",".join(V05_FORMATS))
    parser.add_argument("--max-rows", type=int, help="evenly sample at most this many rows per tensor")
    parser.add_argument("--tune-rows", type=int, default=8)
    parser.add_argument("--fixed-ratio", action="store_true", help="use ratio 2 for all tensors")
    parser.add_argument("--scale", choices=SCALE_NAMES[:-1], default="e4m4")
    parser.add_argument("--compare-config", action="append", default=[], metavar="SCALE:RATIO",
                        help="also score a fixed MXT-H2 configuration on the same weights")
    parser.add_argument("--method", choices=("fast", "exact"), default="fast")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/model/weights.json"))
    args = parser.parse_args()
    if set(args.formats.split(",")) - set(FORMATS) or args.tune_rows < 1 or (args.max_rows is not None and args.max_rows < 1):
        parser.error("invalid formats or sample sizes")
    for spec in args.compare_config:
        try:
            scale, raw = spec.split(":")
            ratio = float(raw)
        except ValueError:
            parser.error("expected a scale representation and a numeric ratio separated by ':'")
        if scale not in SCALE_NAMES[:-1] or not math.isfinite(ratio) or ratio < 1:
            parser.error("invalid scale representation or ratio")
    with Snapshot(locate(args.model, args.revision)) as source:
        report = analyze(source, args)
    write_json(args.output, {"settings": {**vars(args), "output": str(args.output)}, **report})


if __name__ == "__main__":
    main()
