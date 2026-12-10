# PackedScale

**Low-bit weight formats for language models**

PackedScale studies how far language-model weights can be compressed with small scalar alphabets, shared scales, and sensitivity-aware precision allocation. The experiments use Qwen3.5-4B-Base and cover packed weight formats, post-training quantization, quantization-aware training, and native GPU projections.

## Results

| Candidate | Archive bits per weight | MMLU, 1,824 items | WikiText-2 PPL | C4 PPL |
|---|---:|---:|---:|---:|
| BF16 | 16.00 | 76.92% | 11.33 | 14.60 |
| MX-DA2.6 | 2.649 | 62.17% | 18.01 | 22.50 |
| MXQ G24/S6, 100K CE+KL | 2.636 | 59.65% | 17.93 | 22.26 |
| MX7 G24/S4 | 3.054 | 69.63% | 14.44 | 18.57 |

Each perplexity estimate uses 49,152 scored targets per corpus. The archive BPW counts all serialized weights and metadata for the measured inventory. The model-quality report includes paired intervals, long-context results, and comparisons with external formats. [Model quality and format selection](results/V0.7.7.md) · [External GGUF quality comparisons](results/V0.7.5.md)

V0.8 benchmarks individual Qwen attention and MLP projections on an RTX 5060 Ti at batch sizes 1–16. MXQ and MX7 were faster than BF16 on four of five projections at batch 1. Packed MXFP4 stayed faster across all five. The report links the raw runs and compares against cuBLASLt and llama.cpp Vulkan controls. [Native projection experiments](results/V0.8.md)

## Quick start

Run from the repository root with Python 3.10 or later. The NumPy reference codecs and synthetic benchmark can run on CPU.

```console
python -m pip install -e .
python -m unittest discover -s tests -p test_formats.py
python -m benchmarks.synthetic.run --count 4000 --sweep-count 400 --audit-count 400 --output .cache/synthetic-smoke
```

Install `.[model,plots]` for the full test suite, model benchmarks, and figures. The V0.8 CUDA measurements used Windows, Python 3.12, and PyTorch 2.11.0 with CUDA 12.8. Use the environment and archive build commands in the V0.8 report to repeat the measurements. [V0.8 reproduction](results/V0.8.md#reproduction)

## Research artifacts

- [`src/formats`](src/formats) implements the reference codecs and MXW1 binary serialization. [`src/quantization`](src/quantization) implements the numerical search and refitting methods.
- [`benchmarks`](benchmarks) contains synthetic, model-quality, training, and native runtime runners. [`results`](results) contains the version reports, raw measurements, and figures.
- [MXT-H2](SPECIFICATION.md), [MXT2 and vectors](SPECIFICATION_MXT2.md), [MXQ](SPECIFICATION_MXQ.md), [MXI2](SPECIFICATION_MXI2.md), [MX6](SPECIFICATION_MX6.md), [MX7 and INT3](SPECIFICATION_MX7.md), and [MX-DA](SPECIFICATION_MXDA.md) define the binary layouts.
- [Historical reproduction commands](docs/historical-reproduction.md) preserve the earlier setup and benchmark recipes. [Research plan](plan.md) records the hypotheses, decision gates, and follow-on runtime work.

The repository contains Apache-2.0 research code and reported measurements. The reproduction commands download upstream models and datasets separately, under their respective terms. Generated checkpoints and download caches stay local. [License](LICENSE)
