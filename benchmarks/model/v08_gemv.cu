// Packed, weight-only projection prototypes. A warp reduces one output row.
using byte = unsigned char;

__device__ unsigned bits(const byte* data, unsigned offset, unsigned width) {
    const byte* start = data + (offset >> 3);
    const unsigned word = start[0] | (start[1] << 8) | (start[2] << 16);
    return (word >> (offset & 7)) & ((1u << width) - 1);
}

__device__ float bf16(const unsigned short* data, unsigned i) {
    return __uint_as_float(unsigned(data[i]) << 16);
}

template<int Radix, int Width, int Digits, int WordBits, int ScaleBits, int Batch>
__device__ void project(const byte* scale, const byte* codes, const float* coefficients,
                        const int* tables, const unsigned short* x, float* y,
                        int rows, int cols, int groups) {
    constexpr int Words = Width / Digits;
    constexpr int Lanes = Words == 40 ? 8 : Words;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const float* table = coefficients + tables[row];
    const int split = blockIdx.y;
    float sum[Batch] = {};
    for (int group = split * (32 / Lanes) + lane / Lanes; group < groups;
         group += gridDim.y * (32 / Lanes)) {
        const unsigned index = row * groups + group;
        const unsigned scale_code = bits(scale, index * ScaleBits, ScaleBits);
        const float* levels = table + scale_code * Radix;
        #pragma unroll
        for (int word = lane % Lanes; word < Words; word += Lanes) {
            const int column = group * Width + word * Digits;
            unsigned packed = bits(codes, (index * Words + word) * WordBits, WordBits);
            #pragma unroll
            for (int d = 0; d < Digits; ++d) {
                const float weight = levels[packed % Radix];
                packed /= Radix;
                if (column + d < cols) {
                    #pragma unroll
                    for (int b = 0; b < Batch; ++b)
                        sum[b] = fmaf(weight, bf16(x, b * cols + column + d), sum[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < Batch; ++b) {
        for (int delta = 16; delta; delta >>= 1)
            sum[b] += __shfl_down_sync(0xffffffff, sum[b], delta);
        if (!lane) y[(split * Batch + b) * rows + row] = sum[b];
    }
}

#define PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, Batch) \
extern "C" __global__ void Name##_##Batch( \
    const byte* scale, const byte* codes, const float* coefficients, const int* tables, \
    const unsigned short* x, float* y, int rows, int cols, int groups) { \
    project<Radix, Width, Digits, WordBits, ScaleBits, Batch>( \
        scale, codes, coefficients, tables, x, y, rows, cols, groups); \
}

#define BATCHES(Name, Radix, Width, Digits, WordBits, ScaleBits) \
    PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, 1) \
    PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, 2) \
    PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, 4) \
    PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, 8) \
    PROJECT(Name, Radix, Width, Digits, WordBits, ScaleBits, 16)

BATCHES(mxq, 5, 24, 6, 14, 6)
BATCHES(mx7, 7, 24, 6, 17, 4)
BATCHES(int3, 8, 40, 1, 3, 8)
BATCHES(mxfp4, 16, 32, 4, 16, 8)
BATCHES(mxfp8, 256, 32, 2, 16, 8)
BATCHES(nvfp4, 16, 16, 4, 16, 8)

extern "C" __global__ void reduce_splits(const float* partial, float* output, int count, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0;
    for (int split = 0; split < splits; ++split) sum += partial[split * count + i];
    output[i] = sum;
}

__device__ float e4m3(unsigned code) {
    const int exponent = code >> 3;
    const int mantissa = code & 7;
    return exponent ? ldexpf(1.0f + mantissa * 0.125f, exponent - 7) : mantissa * 0.001953125f;
}

__device__ unsigned nearest_e4m3(float value) {
    unsigned lo = 0, hi = 126;
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if (value < e4m3(mid)) hi = mid;
        else lo = mid;
    }
    const float midpoint = .5f * (e4m3(lo) + e4m3(hi));
    return value > midpoint || (value == midpoint && (lo & 1)) ? hi : lo;
}

__device__ unsigned nearest_e2m1(float value) {
    const float boundaries[] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    unsigned code = 0;
    #pragma unroll
    for (int i = 0; i < 7; ++i)
        code += value > boundaries[i] || (value == boundaries[i] && (i & 1));
    return code;
}

template<int Block>
__device__ void quantize_activation(const unsigned short* x, byte* packed, byte* scales, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const int row = blockIdx.y;
    const float value = bf16(x, row * cols + col);
    const float magnitude = fabsf(value);
    float maximum = magnitude;
    for (int delta = Block / 2; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(__activemask(), maximum, delta, Block));
    unsigned code, element;
    if (Block == 16) {
        code = nearest_e4m3(maximum / 6.f);
        const float scale = e4m3(code);
        element = scale ? nearest_e2m1(magnitude / scale) : 0;
        if (value < 0 && element) element |= 8;
        const unsigned neighbor = __shfl_xor_sync(__activemask(), element, 1, Block);
        if (!(col & 1)) packed[(row * cols + col) / 2] = element | (neighbor << 4);
    } else {
        code = maximum ? max(0, min(254, ilogbf(maximum) + 119)) : 0;
        element = maximum ? nearest_e4m3(ldexpf(magnitude, 127 - code)) : 0;
        if (value < 0 && element) element |= 128;
        packed[row * cols + col] = element;
    }
    if (!(col % Block)) {
        const int group = col / Block;
        const int group_tiles = (cols / Block + 3) / 4;
        scales[((row / 128) * group_tiles + group / 4) * 512 + (row % 32) * 16
               + ((row % 128) / 32) * 4 + (group % 4)] = code;
    }
}

extern "C" __global__ void activation_nvfp4(const unsigned short* x, byte* codes, byte* scales, int cols) {
    quantize_activation<16>(x, codes, scales, cols);
}

extern "C" __global__ void activation_mxfp8(const unsigned short* x, byte* codes, byte* scales, int cols) {
    quantize_activation<32>(x, codes, scales, cols);
}
