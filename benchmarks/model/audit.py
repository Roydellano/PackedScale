"""Audit archived H2 payloads, their source weights, and continuous scale error."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import Encoded, dequantize, quantize
from src.formats.scales import scale_table
from src.quantization.oracle import oracle_block
from .checkpoint import _raw, load_model
from .source import MODEL_ID, REVISION, Snapshot, category, locate


def independent_block(raw, scale, ratio=2., global_scale=1.):
    raw = bytes(raw)
    if len(raw) != 10 or any(code > 242 for code in raw[:8]) or raw[8] >= len(scale):
        raise ValueError("invalid H2 superblock")
    return np.array([(byte // 3**j % 3 - 1) * scale[raw[8]] * (ratio if raw[9] & (1 << i) else 1.) * global_scale
                     for i, byte in enumerate(raw[:8]) for j in range(5)])


def audit(source, archive, diagonal, count):
    manifest = json.loads((archive / "manifest.json").read_text())
    inventory = manifest["tensors"]
    if len(inventory) != len(source.tensors) or {entry["name"] for entry in inventory} != source.tensors.keys():
        raise ValueError("archive inventory differs from the source")
    records = []
    with (archive / "weights.bin").open("rb") as stream:
        for entry in inventory:
            name = entry["name"]
            tensor = source.tensors[name]
            if entry["offset"] != stream.tell() or entry["shape"] != tensor.get_shape() or entry["dtype"] != tensor.get_dtype():
                raise ValueError(f"archive shape, offset, or dtype mismatch for {name}")
            if entry["encoding"] == "raw":
                if _raw(tensor) != stream.read(entry["bytes"]):
                    raise ValueError(f"retained precision bytes differ for {name}")
                continue
            if entry["encoding"] != "mxt-h2" or sum(entry["parts"]) != entry["bytes"]:
                raise ValueError(f"expected a complete H2 tensor for {name}")
            width = math.prod(entry["shape"][1:])
            stride = math.ceil(width / 40)
            panels = rows = fallback = 0
            errors = np.zeros(3)
            signal = 0.
            selected = 0
            importance = diagonal.get(name) if entry.get("objective") == "activation-diagonal" else None
            if entry.get("objective") == "activation-diagonal" and importance is None:
                raise ValueError(f"missing calibration diagonal for {name}")
            for i, length in enumerate(entry["parts"]):
                packet = Encoded.from_bytes(stream.read(length))
                table = scale_table(packet.scale, packet.learned)
                packed = np.frombuffer(packet.payload, dtype=np.uint8).reshape(-1, 10)
                if (packet.per_channel or packet.format != "mxt-h2" or packet.shape[1] != width
                        or len(packed) != packet.shape[0] * stride
                        or np.any(packed[:, :8] > 242) or np.any(packed[:, 8] >= len(table))):
                    raise ValueError(f"invalid packed panel for {name}")
                if i in {0, len(entry["parts"]) - 1}:
                    decoded = dequantize(packet)
                    inds = np.unique(np.linspace(0, len(packed) - 1, num=count, dtype=int))
                    for index in inds:
                        row, block = divmod(int(index), stride)
                        start, stop = block * 40, min((block + 1) * 40, width)
                        vector = independent_block(packed[index], table, packet.ratio, packet.global_scale)
                        n = stop - start
                        if not np.array_equal(vector[:n], decoded[row, start:stop]) or vector[n:].any():
                            raise ValueError(f"decoder or padding mismatch for {name} block {index}")
                        x = tensor[rows + row:rows + row + 1].float().numpy().reshape(-1)[start:stop]
                        w = np.ones(n) if importance is None else importance[start:stop].astype(np.float64)
                        params = dict(importance=w, scale=packet.scale, ratio=packet.ratio, global_scale=packet.global_scale)
                        fast = quantize(x, method=manifest["method"], **params)
                        exact = quantize(x, **params)
                        _, oracle = oracle_block(np.pad(x, (0, 40 - n)), np.pad(w, (0, 40 - n)), ratio=packet.ratio)
                        scores = [float(np.dot(w, (x.astype(np.float64) - candidate)**2))
                                  for candidate in (vector[:n], dequantize(exact), oracle[:n])]
                        replay_loss = float(np.dot(w, (x.astype(np.float64) - dequantize(fast))**2))
                        energy = float(np.dot(w, x.astype(np.float64)**2))
                        tolerance = max(1e-30, energy * 1e-10)
                        if abs(scores[0] - replay_loss) > tolerance or scores[1] > scores[0] + tolerance or scores[2] > scores[1] + tolerance:
                            raise ValueError(f"reference objective mismatch for {name} block {index}")
                        fallback += fast.payload != packed[index].tobytes()
                        errors += scores
                        signal += energy
                        selected += 1
                panels += 1
                rows += packet.shape[0]
            if rows != entry["shape"][0]:
                raise ValueError(f"missing archived rows for {name}")
            records.append({"name": name, "category": category(name), "panels": panels, "rows": rows,
                            "sampled_blocks": selected, "equal_objective_reencoded_differences": int(fallback),
                            "signal": signal, "sse": dict(zip(("archive", "exact", "oracle_fp32"), errors.tolist()))})
        if stream.read(1) or stream.tell() != manifest["payload_bytes"]:
            raise ValueError("archive weight file size does not match manifest")
    return records


def cache_probe(model, tokens):
    import torch
    from src.calibration.diagonal import decoder
    from .evaluate import _trace

    reference, layers = _trace(model, tokens, 4)
    with torch.inference_mode():
        ids = torch.as_tensor(tokens[:-1], device=model.device)[None]
        split = ids.shape[-1] // 2
        base = decoder(model)
        head = model.get_output_embeddings()
        single_prefill = base(input_ids=ids, use_cache=True, return_dict=True)
        single_logits = head(single_prefill.last_hidden_state[0, -4:]).float().cpu()
        cached = base(input_ids=ids[:, :split], use_cache=True, return_dict=True)
        continued = base(input_ids=ids[:, split:], cache=cached.cache,
                         use_cache=True, return_dict=True).last_hidden_state
        chunk_logits = head(continued[0, -4:]).float().cpu()
        cached = base(input_ids=ids[:, :-4], use_cache=True, return_dict=True)
        pieces = []
        for index in range(ids.shape[-1] - 4, ids.shape[-1]):
            cached = base(input_ids=ids[:, index:index + 1], cache=cached.cache, use_cache=True, return_dict=True)
            pieces.append(cached.last_hidden_state[0])
        token_logits = head(torch.cat(pieces, dim=0)).float().cpu()
    comparisons = {"cached_full_prefill": single_logits, "cached_two_chunks": chunk_logits, "cached_single_token_steps": token_logits}
    return {"layer_count": len(layers), "relative_logit_norm_error": {label: float((logits - reference).norm() / reference.norm())
            for label, logits in comparisons.items()}, "top1_agreement": {label: float((logits.argmax(-1) == reference.argmax(-1)).float().mean())
            for label, logits in comparisons.items()}}


def runtime_audit(source, archive, tokens, device):
    import torch

    model = load_model(archive, device, archive=True)
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("Qwen embedding and LM head must share one parameter")
    omissions = model.archive_runtime_omissions
    if len(omissions) != 15 or any(not key.startswith("mtp.") for key in omissions):
        raise ValueError("unexpected Qwen inference omissions")
    roles = {"model.language_model.embed_tokens.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
             "model.language_model.layers.0.linear_attn.conv1d.weight", "model.language_model.layers.0.linear_attn.A_log",
             "model.language_model.layers.0.linear_attn.dt_bias", "model.language_model.layers.3.self_attn.o_proj.weight"}
    state = model.state_dict()
    checked = []
    manifest = json.loads((archive / "manifest.json").read_text())
    with (archive / "weights.bin").open("rb") as stream:
        for entry in manifest["tensors"]:
            name = entry["name"]
            if name not in roles:
                continue
            if entry["encoding"] == "raw":
                values = source.tensors[name][...].to(state[name].dtype)
                actual = state[name]
            else:
                stream.seek(entry["offset"])
                q = Encoded.from_bytes(stream.read(entry["parts"][0]))
                values = torch.from_numpy(dequantize(q, dtype=np.float32)[[0, -1]]).to(state[name].dtype)
                actual = state[name][[0, q.shape[0] - 1]].reshape(values.shape)
            torch.testing.assert_close(actual.cpu(), values, atol=0, rtol=0)
            checked.append(name)
    if set(checked) != roles:
        raise ValueError(f"incomplete runtime audit: {roles - set(checked)}")
    return {"tied": True, "runtime_omissions": omissions, "checked_parameters": checked,
            **cache_probe(model, tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--diagonal", type=Path)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--runtime-device")
    parser.add_argument("--cache-only", action="store_true", help="audit cached execution on BF16 or a supplied archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    tokens = list(range(100, 133))
    if args.cache_only:
        model = load_model(args.archive or locate(args.model, args.revision), args.runtime_device or "cpu", archive=bool(args.archive))
        report = {"archive": str(args.archive) if args.archive else None, "settings": {"revision": args.revision,
                  "device": args.runtime_device or "cpu", "token_ids": tokens}, **cache_probe(model, tokens)}
        write_json(args.output, report)
        print(report, flush=True)
        return
    if not args.archive:
        parser.error("the serialization audit requires --archive")
    if args.blocks < 1:
        parser.error("at least one sampled block is required")
    diagonal = {}
    if args.diagonal:
        with np.load(args.diagonal, allow_pickle=False) as data:
            diagonal = {key: data[key] for key in data.files if not key.startswith("__")}
    with Snapshot(locate(args.model, args.revision)) as source:
        records = audit(source, args.archive, diagonal, args.blocks)
        runtime = runtime_audit(source, args.archive, tokens, args.runtime_device) if args.runtime_device else None
    total = sum(row["signal"] for row in records)
    metrics = {mode: sum(row["sse"][mode] for row in records) / total for mode in records[0]["sse"]}
    write_json(args.output, {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                             "sample_nmse": metrics, "runtime": runtime, "seconds": perf_counter() - start,
                             "records": records})
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
