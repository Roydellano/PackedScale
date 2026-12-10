param(
    [Parameter(Mandatory)][string]$Report,
    [Parameter(Mandatory)][string[]]$Archives,
    [string]$Tasks = "",
    [int]$Limit = 16,
    [int]$PplWindows = 32,
    [string]$WindowDirectory = ".cache/recovery",
    [switch]$Long,
    [switch]$SkipPerplexity
)

$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "2"
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetTempPath()) "mxt-hf-ds"
$options = @("--ppl-length", "512", "--wiki-windows", "$PplWindows", "--c4-windows", "$PplWindows",
    "--diagnostic-windows", "4", "--diagnostic-length", "128", "--bootstrap", "1000",
    "--generation-tokens", "8", "--tasks=$Tasks")
if ($SkipPerplexity) { $options += "--perplexity=" }
if ($Tasks) {
    $options += @("--limit", "$Limit", "--generation-max-tokens", "128", "--task-logits-cache", "--task-item-scores")
    if (($Tasks -split ",") -contains "humaneval") {
        $options += @("--humaneval-sandbox", "wsl")
    }
}
if ($Long) { $options += @("--long-lengths", "512", "1024", "2048", "4096") }
if (Test-Path -LiteralPath $Report) {
    $previous = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
    $Archives = @($previous.protocol.archive) + $Archives
    $options += "--resume"
}
$archiveOptions = @()
foreach ($archive in $Archives | Select-Object -Unique) {
    $archiveOptions += @("--archive", $archive)
}
& .\.venv\Scripts\python.exe -u -m benchmarks.model.evaluate --model .cache/qwen35-4b-base @archiveOptions @options --window-dir $WindowDirectory --output $Report
exit $LASTEXITCODE
