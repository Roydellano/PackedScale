"""Measure individual GGUF projections through llama.cpp's Vulkan backend."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes as c
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import bf16_bits
from .v08_gemv import BATCHES, PROJECTIONS


GGUF_TENSORS = dict(zip(PROJECTIONS, (
    "blk.3.attn_k.weight", "blk.3.attn_output.weight", "blk.3.attn_q.weight",
    "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"), strict=True))


class Init(c.Structure):
    _fields_ = [("size", c.c_size_t), ("buffer", c.c_void_p), ("no_alloc", c.c_bool)]


class GgufInit(c.Structure):
    _fields_ = [("no_alloc", c.c_bool), ("context", c.c_void_p)]


Decode = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)


class Traits(c.Structure):
    _fields_ = [("name", c.c_char_p), ("block", c.c_int64), ("interleave", c.c_int64),
                ("size", c.c_size_t), ("quantized", c.c_bool), ("decode", Decode)]


def bind(library, name, result, *args):
    call = getattr(library, name)
    call.argtypes, call.restype = args, result
    return call


class Ggml:
    def __init__(self, directory):
        with os.add_dll_directory(str(directory)):
            base = c.CDLL(str(directory / "ggml-base.dll"))
            vk = c.CDLL(str(directory / "ggml-vulkan.dll"))
        p, z, i, n = c.c_void_p, c.c_size_t, c.c_int, c.c_int64
        specs = {
            "gguf_init_from_file": (p, c.c_char_p, GgufInit), "gguf_free": (None, p),
            "gguf_find_tensor": (n, p, c.c_char_p), "gguf_get_data_offset": (z, p),
            "gguf_get_tensor_offset": (z, p, n), "gguf_get_tensor_ne": (c.POINTER(n), p, n),
            "gguf_get_tensor_type": (i, p, n), "gguf_get_tensor_size": (z, p, n),
            "ggml_get_type_traits": (c.POINTER(Traits), i), "ggml_init": (p, Init), "ggml_free": (None, p),
            "ggml_tensor_overhead": (z,), "ggml_graph_overhead_custom": (z, z, c.c_bool),
            "ggml_new_graph_custom": (p, p, z, c.c_bool), "ggml_new_tensor_2d": (p, p, i, n, n),
            "ggml_mul_mat": (p, p, p, p), "ggml_build_forward_expand": (None, p, p),
            "ggml_backend_alloc_ctx_tensors": (p, p, p), "ggml_backend_buffer_free": (None, p),
            "ggml_backend_free": (None, p), "ggml_backend_name": (c.c_char_p, p),
            "ggml_backend_supports_op": (c.c_bool, p, p), "ggml_backend_synchronize": (None, p),
            "ggml_backend_graph_compute_async": (i, p, p),
            "ggml_backend_tensor_set": (None, p, p, z, z), "ggml_backend_tensor_get": (None, p, p, z, z),
        }
        for name, spec in specs.items():
            setattr(self, name, bind(base, name, *spec))
        self.vk_init = bind(vk, "ggml_backend_vk_init", p, z)


@contextmanager
def resource(pointer, cleanup, name):
    if not pointer:
        raise RuntimeError(f"could not initialize {name}")
    try:
        yield pointer
    finally:
        cleanup(pointer)


def extract(api, path, context, name):
    index = api.gguf_find_tensor(context, name.encode())
    if index < 0:
        raise ValueError(f"GGUF tensor {name} not found in {path}")
    cols, rows = api.gguf_get_tensor_ne(context, index)[:2]
    dtype = api.gguf_get_tensor_type(context, index)
    size = api.gguf_get_tensor_size(context, index)
    with path.open("rb") as stream:
        stream.seek(api.gguf_get_data_offset(context) + api.gguf_get_tensor_offset(context, index))
        packed = np.fromfile(stream, dtype=np.uint8, count=size)
    if packed.nbytes != size:
        raise ValueError(f"truncated GGUF tensor {name}")
    return packed, rows, cols, dtype


def measure(api, backend, packed, dtype, weight, x, expected, repetitions, samples):
    rows, cols = weight.shape
    batch = len(x)
    output = np.empty((batch, rows), dtype=np.float32)
    with ExitStack() as stack:
        size = 3 * api.ggml_tensor_overhead() + api.ggml_graph_overhead_custom(4, False)
        ctx = stack.enter_context(resource(api.ggml_init(Init(size, None, True)), api.ggml_free, "ggml context"))
        w = api.ggml_new_tensor_2d(ctx, dtype, cols, rows)
        activation = api.ggml_new_tensor_2d(ctx, 0, cols, batch)
        result = api.ggml_mul_mat(ctx, w, activation)
        if not api.ggml_backend_supports_op(backend, result):
            raise RuntimeError("Vulkan backend does not support this projection")
        graph = api.ggml_new_graph_custom(ctx, 4, False)
        api.ggml_build_forward_expand(graph, result)
        stack.enter_context(resource(api.ggml_backend_alloc_ctx_tensors(ctx, backend),
                                     api.ggml_backend_buffer_free, "ggml device buffer"))
        api.ggml_backend_tensor_set(w, packed.ctypes.data, 0, packed.nbytes)
        api.ggml_backend_tensor_set(activation, x.ctypes.data, 0, x.nbytes)

        def run(count):
            for _ in range(count):
                if api.ggml_backend_graph_compute_async(backend, graph):
                    raise RuntimeError("Vulkan projection failed")
            api.ggml_backend_synchronize(backend)

        run(4)
        api.ggml_backend_tensor_get(result, output.ctypes.data, 0, output.nbytes)
        error = float(np.linalg.norm(output - expected) / np.linalg.norm(expected))
        if not error < 0.04:
            raise ValueError(f"Vulkan projection relative L2 error exceeded 4% ({error:.6g})")
        timings = []
        for _ in range(samples):
            start = perf_counter()
            run(repetitions)
            timings.append((perf_counter() - start) * 1e6 / repetitions)
    return {"median_us": float(np.median(timings)), "samples_us": timings, "relative_l2_error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--libraries", type=Path, default=Path(".cache/llama-b12977-vulkan"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=list(BATCHES))
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repetitions, args.samples) < 1 or args.device < 0:
        parser.error("repetitions and samples must be positive and device must be nonnegative")
    api = Ggml(args.libraries.resolve())
    results = {}
    start = perf_counter()
    with resource(api.vk_init(args.device), api.ggml_backend_free, "Vulkan backend") as backend:
        backend_name = api.ggml_backend_name(backend).decode()
        for path in args.models:
            rng = np.random.default_rng(1729)
            results[path.stem] = {}
            with resource(api.gguf_init_from_file(os.fsencode(path), GgufInit(True, None)),
                          api.gguf_free, str(path)) as context:
                for label in args.projections:
                    packed, rows, cols, dtype = extract(api, path, context, GGUF_TENSORS[label])
                    traits = api.ggml_get_type_traits(dtype).contents
                    if not traits.decode:
                        raise ValueError(f"missing CPU decoder for {traits.name.decode()}")
                    weight = np.empty((rows, cols), dtype=np.float32)
                    traits.decode(packed.ctypes.data, weight.ctypes.data, rows * cols)
                    batches = {}
                    for batch in args.batches:
                        x = rng.standard_normal((batch, cols), dtype=np.float32)
                        x = (bf16_bits(x).astype(np.uint32) << 16).view(np.float32)
                        batches[batch] = measure(api, backend, packed, dtype, weight, x, x @ weight.T,
                                                 args.repetitions, args.samples)
                    results[path.stem][label] = {"shape": [rows, cols], "ggml_type": traits.name.decode(),
                                                  "device_weight_bytes": packed.nbytes, "batches": batches}
            print(f"Measured {path.stem} on {backend_name}", flush=True)
    write_json(args.output, {"backend": backend_name, "library_directory": args.libraries.name,
                             "repetitions": args.repetitions, "samples": args.samples, "seed": 1729,
                             "wall_seconds": perf_counter() - start, "models": results})


if __name__ == "__main__":
    main()
