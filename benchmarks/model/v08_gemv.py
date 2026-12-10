"""Benchmark native packed projections from existing MXW1 archives on CUDA."""

import argparse
import ctypes as c
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats import scalar
from src.formats.codec import E2M1, E4M3, Encoded, bf16_bits, dequantize
from src.formats.scales import scale_table
from .source import REVISION, Snapshot
from .v077_cuda import check, load_kernels


FORMATS = {
    "mxq": "v076-q5-g24-100k", "mx7": "v073-mx7-g24-s4", "int3": "v071-int3-g40",
    "mxfp4": "mxfp4", "mxfp8": "mxfp8", "nvfp4": "nvfp4",
}
SCALAR_LAYOUTS = {
    ("mxq-scalar", 24, "6x14", 6): "mxq", ("mx7", 24, "6x17", 4): "mx7",
    ("int3", 40, "direct", 8): "int3",
}
PREFIX = "model.language_model.layers."
PROJECTIONS = {
    "k_proj": PREFIX + "3.self_attn.k_proj.weight",
    "o_proj": PREFIX + "3.self_attn.o_proj.weight",
    "q_proj": PREFIX + "3.self_attn.q_proj.weight",
    "gate_proj": PREFIX + "0.mlp.gate_proj.weight",
    "down_proj": PREFIX + "0.mlp.down_proj.weight",
}
BATCHES = (1, 2, 4, 8, 16)


def archive_parts(archive, tensor):
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    entry = next(entry for entry in manifest["tensors"] if entry["name"] == tensor)
    shared = b""
    if "scalar_table" in entry:
        location = entry["scalar_table"]
        with (archive / "scalar-codebooks.bin").open("rb") as books:
            books.seek(location["offset"])
            shared = books.read(location["bytes"])
            if len(shared) != location["bytes"]:
                raise ValueError(f"truncated MXW1 codebook for {tensor}")
    if sum(entry["parts"]) != entry["bytes"]:
        raise ValueError(f"incorrect MXW1 part sizes for {tensor}")
    with (archive / "weights.bin").open("rb") as stream:
        stream.seek(entry["offset"])
        for length in entry["parts"]:
            data = stream.read(length)
            if len(data) != length:
                raise ValueError(f"truncated MXW1 part for {tensor}")
            part = Encoded.from_bytes(data)
            yield replace(part, alphabet=shared) if shared else part


def packed_fields(part):
    if part.scalar is not None:
        layout = scalar.Layout(**{key: part.scalar[key] for key in scalar.Layout.__dataclass_fields__})
        kernel = SCALAR_LAYOUTS[(layout.family, layout.group, layout.packing, layout.scale_bits)]
        scale = scalar.scale_grid(layout, part.learned)
        radix = scalar.FAMILIES[layout.family]
        books = scalar._books(part.alphabet, part.scalar["book_dtype"], radix)
        return kernel, layout.group, layout.scale_bits, layout.word, scale, books
    if part.format not in ("mxfp4", "mxfp8", "nvfp4"):
        raise ValueError(f"unsupported MXW1 format {part.format}")
    levels = E4M3 if part.format == "mxfp8" else E2M1
    if part.format == "mxfp8":
        levels = np.r_[levels, 0.]  # The reserved NaN code never appears in these archives.
    books = np.r_[levels, -levels][None, :]
    scale = E4M3 if part.format == "nvfp4" else scale_table("e8m0")
    return part.format, 16 if part.format == "nvfp4" else 32, 8, (1, 8 if part.format == "mxfp8" else 4), scale, books


def join_bits(parts):
    """Join byte-padded part streams at bit boundaries without changing codes."""
    out = np.zeros((sum(length for _, length in parts) + 7) // 8 + 2, dtype=np.uint8)
    offset = 0
    for data, length in parts:
        first, shift = divmod(offset, 8)
        raw = np.frombuffer(data, dtype=np.uint8)
        if len(raw) != (length + 7) // 8 or (length % 8 and data[-1] >> (length % 8)):
            raise ValueError("invalid length or padding in a packed part")
        out[first:first + len(raw)] |= raw << shift
        if shift:
            out[first + 1:first + len(raw) + 1] |= raw >> (8 - shift)
        offset += length
    return out


def prepare_packed(parts):
    scales, codes, coefficients, offsets, reference = [], [], [], [], []
    unique_tables = {}
    signature = None
    table_size = 0
    for part in parts:
        rows, cols = part.shape
        kernel, width, scale_bits, (digits, word_bits), grid, books = packed_fields(part)
        groups = math.ceil(cols / width)
        current = (kernel, cols, groups)
        if signature is not None and signature != current:
            raise ValueError("packed layouts must agree across all parts of a projection")
        signature = current
        scale_length = rows * groups * scale_bits
        code_length = rows * groups * (width // digits) * word_bits
        scale_bytes = (scale_length + 7) // 8
        scales.append((part.payload[:scale_bytes], scale_length))
        codes.append((part.payload[scale_bytes:], code_length))
        reference.append(bf16_bits(dequantize(part, dtype=np.float32)))
        row_group = (part.scalar or {}).get("book_group", 0) or rows
        for book in books:
            with np.errstate(over="ignore"):
                rounded = bf16_bits((grid * part.global_scale)[:, None] * book)
            table = (rounded.astype(np.uint32) << 16).view(np.float32).ravel()
            # Pad the array for direct addressing by an integer scale code.
            table = np.pad(table, (0, ((1 << scale_bits) - len(grid)) * len(book)))
            key = table.tobytes()
            if key not in unique_tables:
                unique_tables[key] = table_size
                coefficients.append(table)
                table_size += len(table)
            count = min(row_group, rows)
            offsets.extend([unique_tables[key]] * count)
            rows -= count
    kernel, cols, groups = signature
    arrays = (join_bits(scales), join_bits(codes), np.concatenate(coefficients), np.asarray(offsets, dtype=np.int32))
    return kernel, cols, groups, arrays, np.concatenate(reference)


def launch_function(torch, driver, module, name, grid, block, *parameters):
    function = c.c_void_p()
    check(driver.cuModuleGetFunction, c.byref(function), module, name.encode())
    arguments = (c.c_void_p * len(parameters))(*[c.cast(c.pointer(value), c.c_void_p) for value in parameters])

    def launch():
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(driver.cuLaunchKernel, function, *grid, 1, block, 1, 1, 0, stream, arguments, None)

    return launch


def packed_launch(torch, driver, module, kernel, arrays, x, out, groups, splits):
    batch, cols = x.shape
    rows = out.shape[-1]
    partial = out if splits == 1 else torch.empty((splits, batch, rows), device="cuda")
    project = launch_function(torch, driver, module, f"{kernel}_{batch}", (math.ceil(rows / 4), splits), 128,
                              *(c.c_uint64(t.data_ptr()) for t in (*arrays, x, partial)),
                              c.c_int(rows), c.c_int(cols), c.c_int(groups))
    if splits == 1:
        return project, partial
    count = rows * batch
    reduce = launch_function(torch, driver, module, "reduce_splits", (math.ceil(count / 128), 1), 128,
                             c.c_uint64(partial.data_ptr()), c.c_uint64(out.data_ptr()), c.c_int(count), c.c_int(splits))

    def launch():
        project()
        reduce()

    return launch, partial


def event_times(torch, launch, repetitions, samples, output=None):
    # Capture launches once to avoid charging Python submission gaps to the device.
    for _ in range(4):
        launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repetitions):
            captured = launch()
    if output is None:
        output = captured
    # Check replay updates the output on the capture stream.
    output.fill_(float("nan"))
    graph.replay()
    if not output.isfinite().all().item():
        raise RuntimeError("CUDA Graph replay did not write a finite projection output")
    measurements = []
    for _ in range(samples):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        measurements.append(begin.elapsed_time(end) * 1000 / repetitions)
    return {"median_us": float(np.median(measurements)), "samples_us": measurements}


def measure(torch, driver, module, archives, snapshot, label, args, rng):
    tensor = PROJECTIONS[label]
    dense = snapshot.tensors[tensor][:].to(device="cuda", dtype=torch.bfloat16)
    rows, cols = dense.shape
    # Identical seeded BF16 activations across methods for each shape and batch.
    inputs = {b: torch.from_numpy(rng.standard_normal((b, cols), dtype=np.float32)).to("cuda", torch.bfloat16)
              for b in args.batches}
    out = {b: torch.empty((b, rows), device="cuda", dtype=torch.float32) for b in args.batches}
    methods = {"bf16": {b: event_times(torch, lambda: torch.mm(inputs[b], dense.T, out=out[b], out_dtype=torch.float32),
                                      args.repetitions, args.samples, out[b]) for b in args.batches}}
    for name in args.formats:
        kernel, width, groups, arrays, reference = prepare_packed(archive_parts(archives / FORMATS[name], tensor))
        if kernel != name or width != cols or reference.shape != (rows, cols):
            raise ValueError(f"packed projection differs from requested format or dimensions: {name}/{label}")
        reference = torch.from_numpy(reference).view(torch.bfloat16).to("cuda").float()
        logical_bytes = sum(array.nbytes for array in arrays)
        packed = tuple(torch.from_numpy(array).to("cuda") for array in arrays)
        methods[name] = {"device_weight_bytes": logical_bytes, "batches": {}}
        for b in args.batches:
            x = inputs[b]
            expected = x.float() @ reference.T
            timings = {}
            for splits in args.splits:
                launch, workspace = packed_launch(torch, driver, module, kernel, packed, x, out[b], groups, splits)
                launch()
                torch.testing.assert_close(out[b], expected, atol=3e-4, rtol=2e-4)
                error = (out[b] - expected).abs().max().item()
                timings[splits] = {**event_times(torch, launch, args.repetitions, args.samples, out[b]), "max_abs_error": error}
                del workspace
            methods[name]["batches"][b] = timings
        print(f"Measured {label} / {name}", flush=True)
    return {"tensor": tensor, "shape": [rows, cols], "methods": methods}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path(".cache/qwen35-4b-base"))
    parser.add_argument("--archives", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=list(BATCHES))
    parser.add_argument("--splits", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 4])
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if min(args.repetitions, args.samples) < 1:
        parser.error("--repetitions and --samples must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    start = perf_counter()
    source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    driver, module, _ = load_kernels(torch, source)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(1729)
    result = {}
    try:
        with Snapshot(args.snapshot) as snapshot:
            for label in args.projections:
                result[label] = measure(torch, driver, module, args.archives, snapshot, label, args, rng)
    finally:
        torch.cuda.synchronize()
        check(driver.cuModuleUnload, module)
    write_json(args.output, {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                             "torch": str(torch.__version__), "cuda": torch.version.cuda, "source_revision": REVISION,
                             "repetitions": args.repetitions, "samples": args.samples, "seed": 1729,
                             "wall_seconds": perf_counter() - start,
                             "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(), "projections": result})


if __name__ == "__main__":
    main()
