param(
    [ValidateSet("matched", "tasks", "mmlu", "long")][string]$Stage = "matched",
    [string[]]$Labels = @()
)

$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "2"
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetTempPath()) "mxt-hf-ds"
$evalOptions = @()
$baseline = @()
if ($Stage -eq "matched") {
    $output = "results/v071/quality.json"
    if (!(Test-Path $output)) {
        Copy-Item results/v06/quality.json $output
    }
    $baseline = (Get-Content results/v06/quality.json -Raw | ConvertFrom-Json).protocol.archive
    $evalOptions = @("--ppl-length", "512", "--wiki-windows", "32", "--c4-windows", "32",
        "--diagnostic-windows", "4", "--diagnostic-length", "128", "--bootstrap", "1000",
        "--generation-tokens", "8", "--tasks=")
} elseif ($Stage -in @("tasks", "mmlu")) {
    $output = "results/v071/quality-$Stage.json"
    $tasks = "mmlu"
    $sandbox = @()
    if ($Stage -eq "tasks") {
        $tasks += ",arc_challenge,hellaswag,gsm8k,humaneval"
        $sandbox = @("--humaneval-sandbox", "wsl")
    }
    $evalOptions = @("--perplexity=", "--diagnostic-windows", "0", "--length", "2048", "--limit", "16",
        "--tasks", $tasks, "--generation-max-tokens", "128", "--task-logits-cache", "--task-item-scores") + $sandbox
} else {
    $output = "results/v071/quality-long.json"
    if (!(Test-Path $output)) {
        Copy-Item results/v06/quality-long.json $output
    }
    $baseline = (Get-Content results/v06/quality-long.json -Raw | ConvertFrom-Json).protocol.archive
    $evalOptions = @("--perplexity=", "--diagnostic-windows", "0", "--long-lengths", "512", "1024", "2048",
        "4096", "--long-windows", "4", "--long-tail", "128", "--bootstrap", "1000", "--tasks=")
}

if (Test-Path $output) {
    $evalOptions += "--resume"
    $baseline += (Get-Content $output -Raw | ConvertFrom-Json).protocol.archive
}
if (!$Labels.Count -and $Stage -eq "matched") {
    $Labels = @(Get-ChildItem checkpoints -Directory -Filter "v071-*" | ForEach-Object { $_.Name.Substring(5) })
}
$archiveOptions = @()
foreach ($entry in $baseline | Select-Object -Unique) {
    $archiveOptions += @("--archive", $entry)
}
foreach ($label in $Labels) {
    $entry = "$label=checkpoints/v071-$label"
    if ($entry -notin $baseline) {
        $archiveOptions += @("--archive", $entry)
    }
}
& .\.venv\Scripts\python.exe -u -m benchmarks.model.evaluate --model .cache/qwen35-4b-base @archiveOptions @evalOptions --window-dir .cache/recovery --output $output
exit $LASTEXITCODE
