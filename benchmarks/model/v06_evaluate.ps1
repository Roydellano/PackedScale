param(
    [ValidateSet("matched", "tasks", "long")][string]$Stage = "matched",
    [ValidateRange(1, 1000)][int]$TaskLimit = 20,
    [switch]$HumanEval
)

$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "2"
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetTempPath()) "mxt-hf-ds"
$variants = [ordered]@{
    "mxq-2.6" = "checkpoints/v06-mxq-2.6"
    "mxt2-h2" = "checkpoints/v06-mxt2-h2"
    "mxt2-da2" = "checkpoints/v06-mxt2-da2"
    "mxt2-h2-cb-legacy" = "checkpoints/v06-cb-legacy"
    "mxt2-h2-cb-frequency" = "checkpoints/v06-cb-frequency"
    "mxq-2.5" = "checkpoints/v06-mxq-2.5"
    "mxq-2.6-rsqrt8" = "checkpoints/v06-mxq-2.6-rsqrt8"
    "mxt2-da2-student" = "checkpoints/v06-da2-student"
    "mxt2-h2-cb-frequency-qat" = "checkpoints/v06-cb-frequency-qat"
    "mxq-2.6-rsqrt8-qat" = "checkpoints/v06-mxq-rsqrt8-qat"
}
if ($Stage -eq "matched") {
    $output = "results/v06/quality.json"
    if (!(Test-Path $output)) {
        Copy-Item results/recovery/quality.json $output
    }
    $options = @("--ppl-length", "512", "--wiki-windows", "32", "--c4-windows", "32",
        "--diagnostic-windows", "4", "--diagnostic-length", "128", "--bootstrap", "1000",
        "--generation-tokens", "8", "--tasks=")
    $prior = (Get-Content results/recovery/quality.json -Raw | ConvertFrom-Json).protocol.archive
    $selected = @($variants.Keys)
} elseif ($Stage -eq "long") {
    $output = "results/v06/quality-long.json"
    $options = @("--perplexity=", "--diagnostic-windows", "0", "--long-lengths", "512", "1024", "2048",
        "4096", "--long-windows", "4", "--long-tail", "128", "--bootstrap", "1000", "--tasks=")
    $prior = @("mxt-h2-diagonal=checkpoints/mxt-h2-diagonal", "mxfp4=checkpoints/mxfp4",
        "mxt-h2.8=checkpoints/recovery-mxt-h2.8")
    $selected = @("mxq-2.6", "mxq-2.6-rsqrt8", "mxt2-da2", "mxt2-h2-cb-frequency")
} else {
    $name = if ($HumanEval) { "quality-tasks-$TaskLimit-humaneval.json" } else { "quality-tasks-$TaskLimit.json" }
    $output = "results/v06/$name"
    $tasks = "mmlu,arc_challenge,hellaswag,gsm8k"
    $extra = @()
    if ($HumanEval) {
        $tasks += ",humaneval"
        $extra = @("--humaneval-sandbox", "wsl")
    }
    $options = @("--perplexity=", "--diagnostic-windows", "0", "--length", "2048",
        "--tasks", $tasks, "--limit", "$TaskLimit", "--generation-max-tokens", "128", "--task-logits-cache") + $extra
    $prior = @("mxfp4=checkpoints/mxfp4")
    $selected = @("mxt2-h2-cb-frequency", "mxq-2.6-rsqrt8")
}

$archiveArgs = @()
foreach ($archive in $prior) {
    $archiveArgs += @("--archive", $archive)
}
foreach ($label in $selected) {
    $archive = $variants[$label]
    if (Test-Path "$archive/manifest.json") {
        $archiveArgs += @("--archive", "$label=$archive")
    }
}
if (Test-Path $output) {
    $options += "--resume"
}
.\.venv\Scripts\python.exe -u -m benchmarks.model.evaluate --model .cache/qwen35-4b-base @archiveArgs @options --window-dir .cache/recovery --output $output
exit $LASTEXITCODE
