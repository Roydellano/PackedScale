"""Benchmark cuBLASLt block-scaled MXFP8 and NVFP4 with online activation quantization."""

import argparse
import ctypes as c
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.codec import dequantize, quantize
from .v077_cuda import check, load_kernels
from .v08_gemv import BATCHES, PROJECTIONS, archive_parts, event_times, launch_function


def swizzle(scale, torch):
    rows, cols = scale.shape
    padded = torch.nn.functional.pad(scale, (0, -cols % 4, 0, -rows % 128))
    rows, cols = padded.shape
    return padded.reshape(rows // 128, 4, 32, cols // 4, 4).permute(0, 3, 2, 1, 4).flatten()


def measure(torch, driver, module, parts, name, batches, rng, args):
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

    fp4 = name == "nvfp4"
    block = 16 if fp4 else 32
    fmt = torch.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn
    scale_fmt = torch.float8_e4m3fn if fp4 else torch.float8_e8m0fnu
    recipe = ScalingType.BlockWise1x16 if fp4 else ScalingType.BlockWise1x32
    layout = SwizzleType.SWIZZLE_32_4_4
    global_scale, = {part.global_scale for part in parts}
    cols = parts[0].shape[1]
    groups = cols // block
    rows = sum(part.shape[0] for part in parts)
    scales, codes = [], []
    for part in parts:
        if part.format != name or part.shape[1] != cols or cols % block:
            raise ValueError("expected a block-aligned, homogeneous floating-point tensor")
        offset = part.shape[0] * groups
        scales.append(np.frombuffer(part.payload[:offset], dtype=np.uint8).reshape(-1, groups))
        codes.append(np.frombuffer(part.payload[offset:], dtype=np.uint8).reshape(part.shape[0], -1))
    w_scale = swizzle(torch.from_numpy(np.concatenate(scales)).cuda(), torch).view(scale_fmt)
    w_codes = torch.from_numpy(np.concatenate(codes)).cuda().view(fmt).T
    weight = torch.from_numpy(np.concatenate([dequantize(part, dtype=np.float32) for part in parts])).cuda()
    batches_result = {}
    for batch in batches:
        x = torch.from_numpy(rng.standard_normal((batch, cols), dtype=np.float32)).to("cuda", torch.bfloat16)
        x_scale = torch.zeros((math.ceil(batch / 128) * math.ceil(groups / 4) * 512,), device="cuda", dtype=torch.uint8)
        x_codes = torch.empty((batch, cols // (2 if fp4 else 1)), device="cuda", dtype=torch.uint8)
        pack = launch_function(torch, driver, module, f"activation_{name}", (math.ceil(cols / 128), batch), 128,
                               *(c.c_uint64(t.data_ptr()) for t in (x, x_codes, x_scale)), c.c_int(cols))
        packed_x, sx = x_codes.view(fmt), x_scale.view(scale_fmt)
        if fp4:
            activation_global = torch.tensor(1., device="cuda")
            weight_global = torch.tensor(global_scale, device="cuda")
            recipe_pair = [recipe, ScalingType.TensorWise]
            layout_pair = [layout, SwizzleType.NO_SWIZZLE]

            def matmul():
                return scaled_mm(packed_x, w_codes, [sx, activation_global], recipe_pair, [w_scale, weight_global],
                                 recipe_pair, layout_pair, layout_pair, output_dtype=torch.float32)
        else:
            def matmul():
                return scaled_mm(packed_x, w_codes, sx, recipe, w_scale, recipe, layout, layout,
                                 output_dtype=torch.float32)

        def end_to_end():
            pack()
            return matmul()

        output = end_to_end()
        encoded_x = quantize(x.float().cpu().numpy(), name, global_scale=1.0)
        np.testing.assert_array_equal(x_codes.cpu().numpy().ravel(), np.frombuffer(encoded_x.payload[batch * groups:], dtype=np.uint8))
        expected_x = torch.from_numpy(dequantize(encoded_x, dtype=np.float32)).cuda()
        expected = expected_x @ weight.T
        torch.testing.assert_close(output, expected, atol=5e-4, rtol=2e-4)
        batches_result[batch] = {"gemm": event_times(torch, matmul, args.repetitions, args.samples),
                                 "quantize_and_gemm": event_times(torch, end_to_end, args.repetitions, args.samples),
                                 "max_abs_error": (output - expected).abs().max().item()}
    return {"shape": [rows, cols], "device_weight_bytes": w_codes.nbytes + w_scale.nbytes + (4 if fp4 else 0),
            "batches": batches_result}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=list(BATCHES))
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if min(args.repetitions, args.samples) < 1:
        parser.error("repetitions and samples must be positive")
    start = perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path(__file__).with_name("v08_gemv.cu").read_text(encoding="utf-8")
    driver, module, _ = load_kernels(torch, source)
    torch.cuda.reset_peak_memory_stats()
    results = {}
    try:
        for name in ("mxfp8", "nvfp4"):
            rng = np.random.default_rng(1729)
            results[name] = {}
            for label in args.projections:
                parts = list(archive_parts(args.archives / name, PROJECTIONS[label]))
                results[name][label] = measure(torch, driver, module, parts, name, args.batches, rng, args)
                print(f"Measured {name} / {label} through cuBLASLt", flush=True)
    finally:
        torch.cuda.synchronize()
        check(driver.cuModuleUnload, module)
    write_json(args.output, {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                             "torch": str(torch.__version__), "cuda": torch.version.cuda, "seed": 1729,
                             "samples": args.samples, "repetitions": args.repetitions, "wall_seconds": perf_counter()-start,
                             "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(), "formats": results})


if __name__ == "__main__":
    main()
