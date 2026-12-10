"""Stream a complete weight-only checkpoint and restore BF16 reference weights."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import (ADAPTIVE_FORMAT, Encoded, FORMATS, RATIO_FORMATS, VECTOR_FORMAT, bf16_bits,
                               dequantize, infer_global_scale, quantize, statistics)
from src.formats.scales import SCALE_NAMES, fit_codebook, scale_table
from src.formats.second_gen import ADAPTIVE_PROFILES
from src.quantization.hessian import BLOCK_WIDTHS, quantize_hessian, restrict_blocks
from .analyze import select_ratio
from .source import MODEL_ID, REVISION, Snapshot, category, is_weight, locate, panels, sample

ASSETS = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
          "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja",
          "preprocessor_config.json", "video_preprocessor_config.json")


def _raw(tensor):
    import torch

    return tensor[...].reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()


def pack(source, destination, *, codec, device="cpu", method="fast", ratio="2", scale="e4m4", calibration=None,
         calibration_metadata=None, source_id=MODEL_ID, revision=REVISION, hessian_bank=None,
         hessian_width=160, hessian_damp=.01, hessian_sweeps=1, hessian_order=False,
         vector_books=None, profile="reference", mode_tile=1, complexity=0., scalar_settings=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ratio_group = int(ratio.split(":", 1)[1]) if ratio.startswith("group:") else 1
    channel_ratio = ratio == "channel" or ratio.startswith("group:")
    hessian_metadata = None
    if ratio_group < 1 or ratio_group > 256:
        raise ValueError("ratio group must be between one and 256 rows")
    if hessian_bank:
        if (codec not in {"mxt-h2", "mxt2-h2", ADAPTIVE_FORMAT, VECTOR_FORMAT} or channel_ratio
                or ratio == "auto" or scale == "learned" or mode_tile != 1 or complexity):
            raise ValueError("Hessian export requires an 80-bit codec, fixed ratio, and independent superblocks")
        hessian_bank = Path(hessian_bank)
        hessian_metadata = json.loads((hessian_bank / "manifest.json").read_text())
        if hessian_metadata["revision"] != revision or hessian_metadata["width"] % hessian_width:
            raise ValueError("Hessian cache revision or width is incompatible")
    objective = "block-hessian" if hessian_bank else "activation-diagonal" if calibration else "weight-mse"
    inventory = []
    total = quantized = 0
    book_offsets = {}
    usage = {}
    inline_scalar_books = 0
    scalar_layout = None
    cuda = str(device).startswith("cuda")
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats(device)
    with tempfile.TemporaryDirectory(prefix=".packing-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "archive"
        stage.mkdir()
        for name in ASSETS:
            if (source.path / name).is_file():
                shutil.copyfile(source.path / name, stage / name)
        start = perf_counter()
        dictionary_name = "scalar-codebooks.bin" if scalar_settings is not None else "codebooks.bin"
        dictionaries = ((stage / dictionary_name).open("wb")
                        if codec == VECTOR_FORMAT or scalar_settings is not None else nullcontext())
        with (stage / "weights.bin").open("wb") as stream, dictionaries as books_stream:
            for i, (name, tensor) in enumerate(source.tensors.items(), 1):
                shape = tensor.get_shape()
                size = math.prod(shape)
                total += size
                entry = {"name": name, "dtype": tensor.get_dtype(), "shape": shape,
                         "category": category(name), "offset": stream.tell()}
                inventory.append(entry)
                if codec == "bf16" or not is_weight(tensor):
                    stream.write(_raw(tensor))
                    entry.update({"encoding": "raw", "reason": "reference precision" if codec == "bf16"
                                  else "non-matrix or non-floating-point tensor"})
                else:
                    quantized += size
                    width = math.prod(shape[1:])
                    diagonal = calibration.get(name) if calibration else None
                    if diagonal is not None and diagonal.shape != (width,):
                        raise ValueError(f"incompatible activation diagonal for {name}")
                    if scalar_settings is not None:
                        if codec == "mxt-vector":
                            from src.formats.vector_scalar import encode
                        else:
                            from src.formats.scalar import encode

                        settings = scalar_settings(name, tensor, diagonal)
                        layout = settings["layout"]
                        book_group = settings.get("book_group", 0)
                        if getattr(layout, "family", "mxt-vector") != codec:
                            raise ValueError("scalar layout does not match the archive codec")
                        if scalar_layout is None:
                            scalar_layout = layout
                        if layout != scalar_layout:
                            raise ValueError("a scalar archive requires one shared layout")
                        lengths = []
                        row = 0
                        for x in panels(tensor, row_alignment=math.lcm(8, book_group or 1)):
                            options = settings
                            if book_group:
                                start, stop = row // book_group, math.ceil((row + len(x)) / book_group)
                                options = {**settings, "levels": settings["levels"][start:stop]}
                            encoded = encode(x, **options, device=device, method=method, importance=diagonal)
                            book = encoded.alphabet
                            if book_group:
                                inline_scalar_books += len(book)
                            else:
                                if book not in book_offsets:
                                    book_offsets[book] = {"offset": books_stream.tell(), "bytes": len(book)}
                                    books_stream.write(book)
                                entry["scalar_table"] = book_offsets[book]
                                encoded = replace(encoded, alphabet=b"")
                            data = encoded.to_bytes()
                            lengths.append(len(data))
                            stream.write(data)
                            row += len(x)
                        entry.update({"encoding": codec, "parts": lengths, "bytes": stream.tell() - entry["offset"],
                                      "objective": "activation-diagonal" if diagonal is not None else "weight-mse"})
                        if i % 50 == 0:
                            print(f"Packed {i}/{len(source.tensors)} tensors in {perf_counter() - start:.1f}s", flush=True)
                        continue
                    chosen = 2.0
                    learned = None
                    vector_book = None
                    if codec == VECTOR_FORMAT and vector_books:
                        key = name if name in vector_books else category(name)
                        vector_book = vector_books.get(key, vector_books.get("default"))
                        if vector_book is None:
                            raise ValueError(f"no vector book defined for {name}")
                    if codec in RATIO_FORMATS:
                        tuning = sample(tensor, 32) if scale == "learned" and codec != ADAPTIVE_FORMAT else None
                        if tuning is not None:
                            learned = fit_codebook(tuning) if np.any(tuning) and tuning.size >= 40 else scale_table("log8")
                        if ratio == "auto":
                            chosen = select_ratio(tuning if tuning is not None else sample(tensor, 8), codec,
                                                  device=device, importance=diagonal, scale=scale, learned=learned,
                                                  vector_book=vector_book, profile=profile, mode_tile=mode_tile,
                                                  complexity=complexity)
                        elif not channel_ratio:
                            chosen = float(ratio)
                    hessian = None
                    if hessian_bank and name.removesuffix(".weight") in hessian_metadata["counts"]:
                        hessian = restrict_blocks(np.load(hessian_bank / (name + ".npy"), mmap_mode="r"),
                                                  hessian_width, width)
                    global_scale = 1.0
                    if codec in {"mxt-10", "nvfp4"}:
                        maximum = max(float(np.abs(piece).max()) for piece in panels(tensor))
                        global_scale = infer_global_scale(np.array([maximum]), codec)
                    elif codec == "mxq-2.4":
                        global_scale = infer_global_scale(sample(tensor, 32), codec)
                    lengths = []
                    for x in panels(tensor, row_alignment=math.lcm(8, ratio_group)):
                        if codec in RATIO_FORMATS and channel_ratio:
                            chosen = select_ratio(x, codec, device=device, importance=diagonal,
                                                  scope="channel", scale=scale, learned=learned, group=ratio_group,
                                                  vector_book=vector_book, profile=profile, mode_tile=mode_tile,
                                                  complexity=complexity)
                        if hessian is None:
                            encoded = quantize(x, codec, scale=scale, ratio=chosen, method=method, device=device,
                                               importance=diagonal, global_scale=global_scale, learned=learned,
                                               ratio_group=ratio_group, vector_book=vector_book, profile=profile,
                                               mode_tile=mode_tile, complexity=complexity)
                        else:
                            encoded = quantize_hessian(x, hessian, block_width=hessian_width, damp=hessian_damp,
                                                       ratio=chosen, scale=scale, method=method, device=device,
                                                       activation_order=hessian_order, sweeps=hessian_sweeps, codec=codec,
                                                       vector_book=vector_book, profile=profile)
                        if codec in {ADAPTIVE_FORMAT, VECTOR_FORMAT}:
                            field = "mode_counts" if codec == ADAPTIVE_FORMAT else "vector_counts"
                            counts = np.asarray(statistics(encoded)[field], dtype=np.int64)
                            usage.setdefault(field, np.zeros_like(counts))[:] += counts
                        if codec == VECTOR_FORMAT:
                            if encoded.vectors not in book_offsets:
                                book_offsets[encoded.vectors] = {"offset": books_stream.tell(), "bytes": len(encoded.vectors)}
                                books_stream.write(encoded.vectors)
                            entry["vector_table"] = book_offsets[encoded.vectors]
                            encoded = replace(encoded, vectors=b"")
                        data = encoded.to_bytes()
                        stream.write(data)
                        lengths.append(len(data))
                    objective_used = ("activation-diagonal" if diagonal is not None and codec not in {"mxfp8", "mxfp4", "nvfp4"}
                                      else "weight-mse" if codec not in {"mxfp8", "mxfp4", "nvfp4"} else "absmax")
                    entry.update({"encoding": codec, "ratio": ratio if isinstance(chosen, np.ndarray) else chosen,
                                  "parts": lengths,
                                  "objective": "block-hessian" if hessian is not None else objective_used})
                entry["bytes"] = stream.tell() - entry["offset"]
                if i % 50 == 0:
                    print(f"Packed {i}/{len(source.tensors)} tensors in {perf_counter() - start:.1f}s", flush=True)
            payload = stream.tell()
        manifest = {"version": 1, "source": source_id, "revision": revision, "format": codec,
                    "method": method, "scale": scale, "objective": objective, "parameter_count": total,
                    "quantized_parameters": quantized, "quantized_coverage": quantized / total,
                    "payload_bytes": payload, "payload_bpw": 8 * payload / total,
                    "seconds": perf_counter() - start, "tensors": inventory}
        if calibration_metadata is not None:
            manifest["calibration"] = calibration_metadata
        if hessian_metadata is not None:
            manifest["hessian"] = {**hessian_metadata, "optimized_width": hessian_width, "damping": hessian_damp,
                                   "coordinate_sweeps": hessian_sweeps, "activation_order": hessian_order}
        if usage:
            manifest.update({key: value.tolist() for key, value in usage.items()})
        if codec == ADAPTIVE_FORMAT:
            manifest["adaptive"] = {"profile": profile, "mode_tile": mode_tile, "complexity_weight": complexity}
        if codec == VECTOR_FORMAT:
            manifest["vector_metadata"] = {"unique_books": len(book_offsets), "bytes": (stage / "codebooks.bin").stat().st_size}
        if scalar_settings is not None:
            if scalar_layout is None:
                raise ValueError("scalar archive has no eligible tensors")
            manifest["scalar_metadata"] = {"layout": vars(scalar_layout), "nominal_bpw": scalar_layout.nominal_bpw,
                                           "unique_books": len(book_offsets),
                                           "bytes": (stage / dictionary_name).stat().st_size}
            if inline_scalar_books:
                manifest["scalar_metadata"]["inline_dictionary_bytes"] = inline_scalar_books
        if cuda:
            manifest["peak_quantization_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    return manifest


def storage_report(archive):
    archive = Path(archive)
    metadata = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    actual = sum(path.stat().st_size for path in archive.iterdir() if path.is_file())
    higher_precision = [entry for entry in metadata["tensors"] if entry["encoding"] == "raw"]
    retained_bytes = sum(entry["bytes"] for entry in higher_precision)
    result = {"bytes": actual, "bpw": actual * 8 / metadata["parameter_count"],
            "coverage": metadata["quantized_coverage"], "parameters": metadata["parameter_count"],
            "higher_precision_bytes": retained_bytes,
            "higher_precision_bpw": 8 * retained_bytes / metadata["parameter_count"],
            "higher_precision": higher_precision}
    for key in ("adaptive", "vector_metadata", "scalar_metadata", "peak_quantization_allocated_bytes", "mode_counts", "vector_counts"):
        if key in metadata:
            result[key] = metadata[key]
    if "conversion_seconds" in metadata:
        result["conversion_seconds"] = metadata["conversion_seconds"]
    elif "seconds" in metadata:
        result["seconds"] = metadata["seconds"]
    return result


def read_tensor(stream, entry):
    import torch

    names = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
             "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
             "U8": torch.uint8, "BOOL": torch.bool}
    dtype = names[entry["dtype"]]
    shape = entry["shape"]
    stream.seek(entry["offset"])
    if entry["encoding"] == "raw":
        data = bytearray(stream.read(entry["bytes"]))
        return torch.frombuffer(data, dtype=dtype).reshape(shape)
    matrix = np.empty((shape[0], math.prod(shape[1:])), dtype="<u2")
    start = 0
    dictionary = b""
    alphabet = b""
    if "vector_table" in entry:
        location = entry["vector_table"]
        with Path(stream.name).with_name("codebooks.bin").open("rb") as books:
            books.seek(location["offset"])
            dictionary = books.read(location["bytes"])
        if len(dictionary) != location["bytes"] or len(dictionary) not in (2560, 5120):
            raise ValueError(f"truncated or invalid codebook for {entry['name']}")
    if "scalar_table" in entry:
        location = entry["scalar_table"]
        with Path(stream.name).with_name("scalar-codebooks.bin").open("rb") as books:
            books.seek(location["offset"])
            alphabet = books.read(location["bytes"])
        if len(alphabet) != location["bytes"] or not alphabet:
            raise ValueError(f"truncated scalar codebook for {entry['name']}")
    for length in entry["parts"]:
        encoded = Encoded.from_bytes(stream.read(length))
        if dictionary:
            encoded = replace(encoded, vectors=dictionary)
        if alphabet:
            encoded = replace(encoded, alphabet=alphabet)
        nrows = encoded.shape[0]
        matrix[start:start + nrows] = bf16_bits(dequantize(encoded, dtype=np.float32))
        start += nrows
    if start != shape[0]:
        raise ValueError(f"incorrect number of rows for {entry['name']}")
    return torch.from_numpy(matrix.reshape(shape)).view(torch.bfloat16)


def load_model(location, device, *, archive=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(location)
    factory = AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    if not archive:
        return factory.from_pretrained(location, dtype=torch.bfloat16, device_map={"": device},
                                       attn_implementation="sdpa").eval()
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    with init_empty_weights():
        model = factory.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    expected = model.state_dict()
    metadata = json.loads((Path(location) / "manifest.json").read_text(encoding="utf-8"))
    loaded = set()
    with (Path(location) / "weights.bin").open("rb") as stream:
        for entry in metadata["tensors"]:
            name = entry["name"]
            if name in expected:
                values = read_tensor(stream, entry)
                set_module_tensor_to_device(model, name, device, value=values, dtype=expected[name].dtype)
                loaded.add(name)
    model.tie_weights()
    missing = [name for name, tensor in model.state_dict().items() if tensor.is_meta]
    if missing:
        raise ValueError(f"archive is missing model tensors: {missing}")
    model.archive_runtime_omissions = sorted(set(entry["name"] for entry in metadata["tensors"]) - loaded)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--format", choices=FORMATS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="device used for hierarchical search")
    parser.add_argument("--method", choices=("fast", "exact"), default="fast")
    parser.add_argument("--scale", choices=SCALE_NAMES, default="e4m4")
    parser.add_argument("--ratio", default="2", help="numeric ratio, auto, channel, or group:N contiguous output rows")
    parser.add_argument("--diagonal", type=Path, help="activation second moments from the calibration runner")
    parser.add_argument("--hessian-bank", type=Path)
    parser.add_argument("--hessian-width", type=int, choices=BLOCK_WIDTHS, default=160)
    parser.add_argument("--hessian-damp", type=float, default=.01)
    parser.add_argument("--hessian-sweeps", type=int, default=1)
    parser.add_argument("--hessian-order", action="store_true")
    parser.add_argument("--vector-books", type=Path)
    parser.add_argument("--profile", choices=ADAPTIVE_PROFILES, default="reference")
    parser.add_argument("--mode-tile", type=int, default=1)
    parser.add_argument("--complexity", type=float, default=0.)
    args = parser.parse_args()
    books = None
    if args.vector_books:
        data = json.loads(args.vector_books.read_text(encoding="utf-8"))
        if args.format != VECTOR_FORMAT or data["revision"] != args.revision:
            parser.error("vector books require MXT2-H2-CB and the reference revision")
        books = {key: np.asarray(value["values"], dtype=value["dtype"]) for key, value in data["books"].items()}
    calibration = None
    calibration_metadata = None
    if args.diagonal:
        with np.load(args.diagonal, allow_pickle=False) as data:
            calibration = {key: data[key] for key in data.files if not key.startswith("__")}
            if "__metadata__" in data:
                calibration_metadata = json.loads(data["__metadata__"].item())
        if not calibration:
            parser.error("activation diagonal file has no calibrated tensors")
        if calibration_metadata and calibration_metadata.get("sequential"):
            expected = (args.format, args.scale, args.method)
            recorded = tuple(calibration_metadata[key] for key in ("format", "scale", "method"))
            if expected != recorded or args.ratio in {"auto", "channel"} or args.ratio.startswith("group:") or float(args.ratio) != calibration_metadata["ratio"]:
                parser.error("sequential calibration must match the encoder format, scale, ratio, and method")
    with Snapshot(locate(args.model, args.revision)) as source:
        manifest = pack(source, args.output, codec=args.format, device=args.device, method=args.method,
                        ratio=args.ratio, scale=args.scale, calibration=calibration, source_id=args.model,
                        calibration_metadata=calibration_metadata, revision=args.revision, hessian_bank=args.hessian_bank,
                        hessian_width=args.hessian_width, hessian_damp=args.hessian_damp,
                        hessian_sweeps=args.hessian_sweeps, hessian_order=args.hessian_order,
                        vector_books=books, profile=args.profile, mode_tile=args.mode_tile, complexity=args.complexity)
    print(f"{manifest['payload_bpw']:.4f} payload BPW, {manifest['quantized_coverage']:.2%} quantized coverage")


if __name__ == "__main__":
    main()
