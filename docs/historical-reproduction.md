# Historical reproduction commands

## V0.7.1 independent scalar representations

[MXI2](../SPECIFICATION_MXI2.md), [MXQ](../SPECIFICATION_MXQ.md#v071-scalar-extension), [MX6](../SPECIFICATION_MX6.md), and [MX7 and INT3](../SPECIFICATION_MX7.md) share a scalar reference encoder and an MXW1 archive extension. The [V0.7.1 report](../results/V0.7.1.md) links measured quality, packed storage, and reproduction commands.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m benchmarks.model.v071 screen --output results/v071/screen.json
& $py -m benchmarks.model.v071 pack --variants i2-g20-s4-r4,q5-6x14-g24-s6,mx7-g80-learned --output results/v071/example-archives.json
& benchmarks/model/v071_evaluate.ps1 -Stage matched
& $py -m benchmarks.model.v071_frontier
```

## V0.6 second-generation formats

[MXT2](../SPECIFICATION_MXT2.md) describes the backward-compatible H2 block, dual adaptive blocks and five-weight vector dictionaries. [MXQ](../SPECIFICATION_MXQ.md) describes compact quinary layouts and the numerical conversion from H2.8. [The V0.6 report](../results/V0.6.md) links the experiments and raw results.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m benchmarks.model.convert_mxq --source checkpoints/recovery-mxt-h2.8 --output checkpoints/v06-mxq-2.6 --report results/v06/mxq-conversion.json --verify-windows .cache/recovery/wikitext2.json
& benchmarks/model/v06_evaluate.ps1 -Stage matched
& $py -m benchmarks.model.pareto results/v06/quality.json --output results/v06/pareto.png
```

The matched script evaluates complete V0.6 archives it finds under `checkpoints/` and appends to a V0.6 copy of the historical evaluation. Each version report gives its archive creation commands.

MXT-H2 is an experimental ternary weight format. A 40-weight superblock occupies 10 bytes, including one 8-bit base scale and eight 1-bit group modifiers. This repository implements packed weight reconstruction and model-quality evaluation through V0.5. The reference inference path reconstructs the weights into BF16 before evaluation.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e '.[model,plots]'
$env:HF_HOME = Join-Path (Get-Location) '.cache/huggingface'
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetTempPath()) 'mxt-hf-ds'
```

`pip install -e .` is sufficient for the CPU codec, CPU tests, and synthetic benchmark without plots. The short Windows datasets cache path avoids long lock filenames. The model tools use the pinned Qwen3.5-4B-Base snapshot by default. Pass `--model PATH` to reuse a local safetensors snapshot. The source weights take about 9.3 GB of disk space. Leave space for the packed checkpoints and dataset cache.

## Run the experiments

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m benchmarks.synthetic.run --plots
.\.venv\Scripts\python.exe -m benchmarks.model.analyze
.\.venv\Scripts\python.exe -m benchmarks.model.calibrate
.\.venv\Scripts\python.exe -m benchmarks.model.checkpoint --format mxt-h2 --device cuda --output checkpoints/mxt-h2
.\.venv\Scripts\python.exe -m benchmarks.model.checkpoint --format mxt-h2 --device cuda --diagonal results/model/diagonal.npz --output checkpoints/mxt-h2-diagonal
```

The weight analysis reads all rows by default. `--max-rows 16` samples evenly within every matrix. Reference search uses `--method exact`, and the checkpoint CLI defaults to the audited `fast` search. Use `--ratio auto` to tune once per tensor or `--ratio channel` to tune per output channel. `calibrate --sequential` replays each quantized decoder prefix. Use the same codec, scale, ratio, and search method for replay and export.

The BF16 evaluator reads the source checkpoint. For the comparison, create the packed checkpoints with the same exporter and pass each one with `--archive`.

```powershell
$formats = 'mxfp8','mxfp4','nvfp4','t158-absmean','t158-opt','mxt-10','mxt-h2.3','mxt-h2.8'
foreach ($format in $formats) {
    .\.venv\Scripts\python.exe -m benchmarks.model.checkpoint --format $format --device cuda --output "checkpoints/$format"
    if ($LASTEXITCODE) { throw "Packing $format failed" }
}
$archives = @()
foreach ($format in ($formats + 'mxt-h2' + 'mxt-h2-diagonal')) {
    $archives += '--archive', "$format=checkpoints/$format"
}
.\.venv\Scripts\python.exe -m benchmarks.model.evaluate @archives --humaneval-sandbox wsl
```

For HumanEval on Windows, the command uses Ubuntu 24.04 on WSL with Bubblewrap. `--wsl-distribution` selects another installed distribution. On Linux, use `--humaneval-sandbox bubblewrap`. An already isolated environment can use the harness's native scorer with `HF_ALLOW_CODE_EVAL=1`. WikiText-2 uses the complete test split by default, and C4 uses 128 windows from English validation. Small `--limit` values and shorter windows are appropriate for integration checks. The evaluator writes perplexity, task scores, BF16 logit agreement, per-layer reconstruction error, storage, and peak CUDA memory across formats.

- [Binary and numerical specification](../SPECIFICATION.md)
- [V0.1 reference report](../results/V0.1.md)
- [V0.2 synthetic report](../results/V0.2.md)
- [V0.3 Qwen weights report](../results/V0.3.md)
- [V0.4 quantization report](../results/V0.4.md)
- [V0.5 evaluation report](../results/V0.5.md)

## Quality recovery experiments

These commands reproduce the V0.5 recovery study and use the original output paths. The following commands assume the pinned snapshot is at `.cache/qwen35-4b-base` and the V0.5 activation-aware checkpoint is at `checkpoints/mxt-h2-diagonal`.

```powershell
$m = '.cache/qwen35-4b-base'
foreach ($corpus in 'wikitext2','c4','calibration') {
    $windows = if ($corpus -eq 'calibration') { 128 } else { 32 }
    .\.venv\Scripts\python.exe -m benchmarks.model.prepare --model $m --corpus $corpus --windows $windows --output ".cache/recovery/$corpus.json"
}
.\.venv\Scripts\python.exe -m benchmarks.model.audit --model $m --archive checkpoints/mxt-h2 --blocks 3 --runtime-device cuda --output results/recovery/audit-mse.json
.\.venv\Scripts\python.exe -m benchmarks.model.audit --model $m --archive checkpoints/mxt-h2-diagonal --diagonal results/model/diagonal.npz --blocks 3 --output results/recovery/audit-diagonal.json
.\.venv\Scripts\python.exe -m benchmarks.model.sensitivity --model $m --archive checkpoints/mxt-h2-diagonal --window-file .cache/recovery/wikitext2.json --components all --match '^(layer\.|role\.|tied_|embedding_|lm_head_)' --quantize-recurrent --windows 2 --length 256 --output results/recovery/sensitivity.json
.\.venv\Scripts\python.exe -m benchmarks.model.hessian --model $m --calibration .cache/recovery/calibration.json --evaluation .cache/recovery/wikitext2.json --count 16 --eval-count 8 --rows 32 --projection model.language_model.layers.3.self_attn.o_proj --projection model.language_model.layers.0.linear_attn.out_proj --bank .cache/recovery/hessian --output results/recovery/hessian.json
```

Use `sensitivity --components tensors --match PATTERN` for individual projections. Use `scale_study` to compare serialized scale tables and ratio scopes on held-out columns. `checkpoint --ratio group:N` stores one choice for each group of N output channels. `checkpoint --scale learned` fits a separate scale table per tensor. `refit` takes measured covariances from a Hessian bank and writes fully serializable replacement matrices. `overlay --stage hessian` applies those replacements to a copy of the original archive. The original packed rows outside the intervention retain their bytes.

```powershell
$names = 'mxfp4','mxt-h2','mxt-h2-diagonal','mxfp8','nvfp4','t158-absmean','t158-opt','mxt-10'
$archives = @()
foreach ($name in $names) { $archives += '--archive', "$name=checkpoints/$name" }
.\.venv\Scripts\python.exe -m benchmarks.model.evaluate --model $m @archives --window-dir .cache/recovery --ppl-length 512 --wiki-windows 32 --c4-windows 32 --diagnostic-windows 4 --diagnostic-length 128 --bootstrap 1000 --generation-tokens 8 --tasks= --output results/recovery/quality.json
.\.venv\Scripts\python.exe -m benchmarks.model.pareto results/recovery/quality.json --output results/recovery/pareto.png
```

The cached run uses 16,384 test tokens per corpus. Omit `--window-dir` and `--wiki-windows` for the complete WikiText-2 split. Use `--long-lengths 1024 2048 4096` to compare context lengths. The cached windows can form longer contiguous windows where enough data is present. Use `--humaneval-sandbox wsl` and omit `--tasks=` for the complete task suite. To append a newly packed archive to a matched run, include all the original archive arguments and add `--resume`.

```powershell
foreach ($variant in 'mxt-h1.8','mxt-h1.9','mxt-h2.05','mxt-h2.3','mxt-h2.8') {
    .\.venv\Scripts\python.exe -m benchmarks.model.checkpoint --model $m --format $variant --device cuda --diagonal results/model/diagonal.npz --output "checkpoints/recovery-$variant"
}
.\.venv\Scripts\python.exe -m benchmarks.model.refit --model $m --bank .cache/recovery/hessian --projection model.language_model.layers.0.linear_attn.out_proj:320 --projection model.language_model.layers.3.self_attn.o_proj:640 --output .cache/recovery/refits
.\.venv\Scripts\python.exe -m benchmarks.model.overlay --base checkpoints/mxt-h2-diagonal --run .cache/recovery/refits/model.language_model.layers.0.linear_attn.out_proj --run .cache/recovery/refits/model.language_model.layers.3.self_attn.o_proj --stage hessian --output checkpoints/recovery-hessian
```

```powershell
.\.venv\Scripts\python.exe -m benchmarks.model.adapt --model $m --archive checkpoints/mxt-h2-diagonal --calibration .cache/recovery/calibration.json --evaluation .cache/recovery/wikitext2.json --projection model.language_model.layers.0.linear_attn.out_proj --student-inputs --transforms --output results/recovery/qat-h2
.\.venv\Scripts\python.exe -m benchmarks.model.overlay --base checkpoints/mxt-h2-diagonal --run results/recovery/qat-h2 --stage latent --output checkpoints/recovery-h2-qat
.\.venv\Scripts\python.exe -m benchmarks.model.distill --model $m --archive checkpoints/mxt-h2-diagonal --calibration .cache/recovery/calibration.json --evaluation .cache/recovery/wikitext2.json --count 16 --eval-count 8 --length 512 --rows 32 --output results/recovery/distill-h2
```

The adaptation runner reports both consumed training tokens and unique positions visited in its calibration cache. Use `--stages latent --codec t158-opt` or `--codec mxt-10` for matched controls on the corresponding base archives. To test progressive precision, start with a BF16 export and overlay whole tensors in the chosen order. Its manifest accounts for every retained tensor. The transform probe is isolated at a paired linear operator and records the cost of applying the same transformation to the weight and its input.

- [V0.5.1 audit, sensitivity, and PTQ](../results/V0.5.1.md)
- [V0.5.2 representation and reconstruction](../results/V0.5.2.md)
- [V0.5.3 QAT and distillation](../results/V0.5.3.md)
- [V0.5.4 validation and format decision](../results/V0.5.4.md)
