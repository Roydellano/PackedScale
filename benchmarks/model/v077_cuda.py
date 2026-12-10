"""Measure standalone CUDA decode kernels with NVRTC and the installed driver."""

import argparse
import ctypes as c
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmarks.metrics import write_json
from src.formats.scalar import Layout, _pack, scale_grid

SOURCE = r"""
using u32 = unsigned int;
using u64 = unsigned long long;
__device__ unsigned extract(const u32 *input, u64 bit, int bits) {
    const u64 word = input[bit >> 5] | (static_cast<u64>(input[(bit >> 5) + 1]) << 32);
    return (word >> (bit & 31)) & ((1u << bits) - 1);
}
template<int R, int K, int B, int OFFSET = 0>
__device__ void arithmetic(const u32 *input, unsigned char *out, int i) {
    unsigned code = extract(input, static_cast<u64>(i) * B + OFFSET, B);
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        out[i*K + j] = code % R;
        code /= R;
    }
}
template<int R3, int B>
__device__ void lookup(const u32 *input, unsigned char *out, const u32 *table, int i) {
    const unsigned code = extract(input, static_cast<u64>(i) * B, B);
    const u32 left = table[code % R3], right = table[code / R3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        out[6*i + j] = left >> (8*j);
        out[6*i + j + 3] = right >> (8*j);
    }
}
#define ARITH(NAME,R,K,B) \
extern "C" __global__ void NAME(const u32 *x, unsigned char *out, const u32*, int n) { \
    const int i = blockIdx.x*blockDim.x+threadIdx.x; \
    if (i < n) arithmetic<R,K,B>(x,out,i); \
}
ARITH(q3,5,3,7)
ARITH(q6,5,6,14)
ARITH(s6,7,6,17)
ARITH(s10,7,10,29)
ARITH(int3,8,1,3)
extern "C" __global__ void s6_offset3(const u32 *x, unsigned char *out, const u32*, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) arithmetic<7,6,17,3>(x,out,i);
}
extern "C" __global__ void s16(const u32 *x, unsigned char *out, const u32*, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const u64 bit = static_cast<u64>(i) * 45;
    const u32 *start = x + (bit >> 5);
    const unsigned shift = bit & 31;
    const u64 pair = start[0] | (static_cast<u64>(start[1]) << 32);
    u64 code = pair >> shift;
    if (shift > 19) code |= static_cast<u64>(start[2]) << (64-shift);
    code &= (1ull << 45) - 1;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        out[16*i+j] = code % 7;
        code /= 7;
    }
}
#define LUT(NAME,R3,B) \
extern "C" __global__ void NAME(const u32 *x, unsigned char *out, const u32 *table, int n) { \
    const int i = blockIdx.x*blockDim.x+threadIdx.x; \
    if (i < n) lookup<R3,B>(x,out,table,i); \
}
LUT(q6_lut,125,14)
LUT(s6_lut,343,17)
extern "C" __global__ void s6_shared(const u32 *x, unsigned char *out, const u32 *table, int n) {
    __shared__ u32 cache[343];
    for (int j = threadIdx.x; j < 343; j += blockDim.x) cache[j] = table[j];
    __syncthreads();
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) lookup<343,17>(x,out,cache,i);
}
extern "C" __global__ void factorized(const u32 *x, unsigned char *out, const u32 *table, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const u64 index_bit = static_cast<u64>(i)*7;
    const u64 second = (static_cast<u64>(n)*7+7) & ~7ull;
    reinterpret_cast<u32*>(out)[i*2] = table[extract(x, index_bit, 7)];
    reinterpret_cast<u32*>(out)[i*2+1] = table[128+extract(x, second + index_bit, 7)];
}
extern "C" __global__ void flat6(const u32 *x, unsigned char *out, const u32 *table, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const unsigned index = extract(x, static_cast<u64>(i)*11, 11);
    u32 *output = reinterpret_cast<u32*>(out) + i*3;
    #pragma unroll
    for (int j = 0; j < 3; ++j) output[j] = table[index*3+j];
}
extern "C" __global__ void q6_scale(const u32 *x, float *out, const u32 *table, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const u64 weights = (((static_cast<u64>(n)+3)/4)*6+7) & ~7ull;
    const int idx = extract(x, static_cast<u64>(i/4)*6, 6);
    const float scale = reinterpret_cast<const float*>(table)[idx];
    unsigned value = extract(x, weights + static_cast<u64>(i)*14, 14);
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        out[6*i+j] = (static_cast<int>(value % 5)-2) * scale;
        value /= 5;
    }
}
extern "C" __global__ void q6_dot(const u32 *x, float *out, const u32 *table, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const u64 weights = (((static_cast<u64>(n)+3)/4)*6+7) & ~7ull;
    const u64 input_offset = (weights + static_cast<u64>(n)*14 + 31) >> 5;
    const float *activation = reinterpret_cast<const float*>(x + input_offset) + i*6;
    const int idx = extract(x, static_cast<u64>(i/4)*6, 6);
    unsigned value = extract(x, weights + static_cast<u64>(i)*14, 14);
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        sum += (static_cast<int>(value % 5)-2) * activation[j];
        value /= 5;
    }
    out[i] = reinterpret_cast<const float *>(table)[idx] * sum;
}
"""

CASES = (
    ("q3", 5, 3, 7, "arithmetic"), ("q6", 5, 6, 14, "arithmetic"),
    ("q6_lut", 5, 6, 14, "lookup"), ("s6", 7, 6, 17, "arithmetic"),
    ("s6_lut", 7, 6, 17, "lookup"), ("s6_shared", 7, 6, 17, "lookup"),
    ("s6_offset3", 7, 6, 17, "offset"), ("s16", 7, 16, 45, "arithmetic"),
    ("s10", 7, 10, 29, "arithmetic"), ("int3", 8, 1, 3, "arithmetic"),
    ("factorized", 128, 8, 14, "product"), ("flat6", 2048, 6, 11, "flat"),
    ("q6_scale", 5, 6, 14, "scale"), ("q6_dot", 5, 6, 14, "dot"),
)


def check(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def load_kernels(torch, source=SOURCE):
    directory = Path(torch.__file__).parent / "lib"
    with os.add_dll_directory(str(directory)):
        compiler = c.CDLL(str(directory / "nvrtc64_120_0.dll"))
    program = c.c_void_p()
    check(compiler.nvrtcCreateProgram, c.byref(program), source.encode(), b"microscaling.cu", 0, None, None)
    major, minor = torch.cuda.get_device_capability()
    architecture = f"--gpu-architecture=compute_{major}{minor}".encode()
    flags = (c.c_char_p * 3)(architecture, b"--std=c++14", b"--restrict")
    try:
        status = compiler.nvrtcCompileProgram(program, len(flags), flags)
        length = c.c_size_t()
        if status:
            check(compiler.nvrtcGetProgramLogSize, program, c.byref(length))
            messages = c.create_string_buffer(length.value)
            check(compiler.nvrtcGetProgramLog, program, messages)
            raise RuntimeError(messages.value.decode(errors="replace"))
        check(compiler.nvrtcGetPTXSize, program, c.byref(length))
        ptx = c.create_string_buffer(length.value)
        check(compiler.nvrtcGetPTX, program, ptx)
    finally:
        check(compiler.nvrtcDestroyProgram, c.byref(program))
    torch.empty(1, device="cuda")
    driver = c.WinDLL("nvcuda.dll")
    module = c.c_void_p()
    check(driver.cuModuleLoadData, c.byref(module), ptx)
    entries = re.findall(r"\.entry (\w+)\([^)]*\)\s*\{([^}]*)\}", ptx.value.decode("ascii"), re.S)
    ptx_counts = {name: sum(bool(re.match(r"\s*(?:@!?%\w+\s+)?[a-z][\w.]*\s*.*;", line))
                           for line in body.splitlines()) for name, body in entries}
    return driver, module, ptx_counts


def fixture(case, count, rng):
    _, radix, digits, bits, method = case
    word_type = np.uint64 if bits > 32 else np.uint32
    limit = (1 << bits) if method in ("product", "flat") else radix ** digits
    words = rng.integers(0, limit, count, dtype=word_type)
    body = _pack(words, bits)
    if method == "offset":
        real_bits = np.unpackbits(np.frombuffer(body, dtype=np.uint8), bitorder="little")[:count*bits]
        body = np.packbits(np.r_[np.zeros(3, dtype=np.uint8), real_bits], bitorder="little").tobytes()
    table = np.zeros(1, dtype=np.uint32)
    if method == "product":
        values = rng.integers(0, 256, size=(256, 4), dtype=np.uint8)
        table = values.view("<u4").ravel()
        exact = np.c_[values[words & 127], values[128 + (words >> 7)]]
        body = _pack(words & 127, 7) + _pack(words >> 7, 7)
    elif method == "flat":
        values = rng.normal(size=(radix, digits)).astype(np.float16)
        table = values.view("<u4").ravel()
        exact = values[words]
    else:
        exact = (words[:, None] // (radix ** np.arange(digits, dtype=word_type)) % radix).astype(np.uint8)
    if method == "lookup":
        table = sum((np.arange(radix ** 3, dtype=np.uint32) // radix**j % radix) << (j * 8) for j in range(3))
    if method in ("scale", "dot"):
        grid = scale_grid(Layout("mxq-scalar", 24, 6, "6x14", scale="log-relative")).astype(np.float32)
        table = grid.view("<u4")
        code = rng.integers(0, 64, (count+3)//4, dtype=np.uint8)
        body = _pack(code, 6) + body
        values = exact.astype(np.float32) - 2
        scale = grid[code[np.arange(count)//4]]
        if method == "dot":
            activations = rng.integers(-32, 33, values.shape).astype("<f4")
            body += b"\0" * (-len(body) % 4) + activations.tobytes()
            exact = (values * activations).sum(1) * scale
        else:
            exact = values * scale[:, None]
    input_bytes = body + b"\0" * (8 + (-len(body) % 4))
    return np.frombuffer(input_bytes, dtype=np.uint8).copy(), table, exact


def measure(torch, driver, module, case, words, repetitions, rng):
    name, _, digits, _, method = case
    data, lookup, expected = fixture(case, words, rng)
    # Pass the original 32-bit LUT words through a signed PyTorch view.
    x = torch.from_numpy(data).to("cuda")
    table = torch.from_numpy(lookup.view(np.int32)).to("cuda")
    output = torch.empty(expected.shape, device="cuda", dtype=torch.from_numpy(expected).dtype)
    function = c.c_void_p()
    check(driver.cuModuleGetFunction, c.byref(function), module, name.encode())
    parameters = [c.c_uint64(x.data_ptr()), c.c_uint64(output.data_ptr()),
                  c.c_uint64(table.data_ptr()), c.c_int(words)]
    arguments = (c.c_void_p * len(parameters))(*[c.cast(c.pointer(a), c.c_void_p) for a in parameters])
    stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
    block = 128

    def launch():
        check(driver.cuLaunchKernel, function, (words+block-1)//block, 1, 1, block, 1, 1,
              0, stream, arguments, None)

    for _ in range(8):
        launch()
    np.testing.assert_array_equal(output.cpu().numpy(), expected)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    host_start = perf_counter()
    for _ in range(repetitions):
        launch()
    host_seconds = (perf_counter() - host_start) / repetitions
    stop.record()
    stop.synchronize()
    seconds = start.elapsed_time(stop) / (1000 * repetitions)
    attributes = {}
    for key, attr in (("registers_per_thread", 4), ("static_shared_bytes_per_block", 1),
                      ("local_bytes_per_thread", 3)):
        result = c.c_int()
        check(driver.cuFuncGetAttribute, c.byref(result), attr, function)
        attributes[key] = result.value
    resident = c.c_int()
    check(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor, c.byref(resident), function, block, c.c_size_t(0))
    limit = c.c_int()
    check(driver.cuDeviceGetAttribute, c.byref(limit), 39, torch.cuda.current_device())
    return {**attributes, "seconds": seconds, "decoded_weights_per_second": words * digits / seconds,
            "residency_occupancy_bound": resident.value * block / limit.value,
            "logical_input_and_output_gb_per_s": (data.nbytes-8+expected.nbytes) / seconds / 1e9,
            "python_driver_submission_seconds": host_seconds,
            "words": words, "lut_bytes": lookup.nbytes, "output_bytes": expected.nbytes, "operation": method}


def measure_empty_dispatch(torch, driver, module, launches=1024):
    names = ("q3", "q6", "s6", "int3")
    functions = {}
    for name in names:
        function = c.c_void_p()
        check(driver.cuModuleGetFunction, c.byref(function), module, name.encode())
        functions[name] = function
    parameters = [c.c_uint64(0), c.c_uint64(0), c.c_uint64(0), c.c_int(0)]
    arguments = (c.c_void_p * len(parameters))(*[c.cast(c.pointer(a), c.c_void_p) for a in parameters])
    stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
    result = {}
    for key, schedule in (("uniform", ("q6",)*launches), ("alternating_tiers", names*(launches//len(names)))):
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for name in names:
            check(driver.cuLaunchKernel, functions[name], 1, 1, 1, 1, 1, 1, 0, stream, arguments, None)
        start.record()
        begin = perf_counter()
        for name in schedule:
            check(driver.cuLaunchKernel, functions[name], 1, 1, 1, 1, 1, 1, 0, stream, arguments, None)
        host = perf_counter() - begin
        stop.record()
        stop.synchronize()
        result[key] = {"launches": len(schedule), "host_seconds_per_launch": host/len(schedule),
                       "event_seconds_per_launch": start.elapsed_time(stop)/(1000*len(schedule))}
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--words", type=int, default=1 << 20)
    parser.add_argument("--repetitions", type=int, default=80)
    args = parser.parse_args()
    start = perf_counter()
    driver, module, ptx_counts = load_kernels(torch)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(1729)
    result = {case[0]: measure(torch, driver, module, case, args.words, args.repetitions, rng) for case in CASES}
    dispatch = measure_empty_dispatch(torch, driver, module)
    check(driver.cuModuleUnload, module)
    for name, line in result.items():
        line["static_ptx_instructions"] = ptx_counts.get(name)
    write_json(args.output, {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                             "cases": result, "repetitions": args.repetitions, "empty_dispatch": dispatch,
                             "wall_seconds": perf_counter()-start,
                             "timed_cuda_seconds": args.repetitions * sum(x["seconds"] for x in result.values()),
                             "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
                             "scope": "standalone native decoding and a six-weight partial dot product"})


if __name__ == "__main__":
    main()
