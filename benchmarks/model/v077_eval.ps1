param(
    [string]$AdaptiveQuality = "results/v074/quality.json",
    [string]$ExtendedWindows = ".cache/v077/eval-windows",
    [string]$OutputDirectory = "results/v077"
)

$ErrorActionPreference = "Stop"
$mxtEvaluation = Join-Path $PSScriptRoot "v07_eval.ps1"
$mxtAdaptive = Get-Content -LiteralPath $AdaptiveQuality -Raw | ConvertFrom-Json -AsHashtable
$mxtProfiles = foreach ($name in ("mxda26", "mxda28", "mxda30", "mxda32")) {
    $row = $mxtAdaptive.results[$name]
    if (!$row) { throw "Missing measured quality for $name" }
    [pscustomobject]@{
        Key = $name
        Archive = ($mxtAdaptive.protocol.archive | Where-Object { $_ -like "$name=*" })
        BPW = $row.storage.bpw
        GeometricPPL = [Math]::Sqrt($row.perplexity.wikitext2.perplexity * $row.perplexity.c4.perplexity)
    }
}
if (Test-Path -LiteralPath "checkpoints/v074-layer28/manifest.json") {
    $mxtControlArchive = "mxda-layer28=checkpoints/v074-layer28"
    $mxtControlPath = "results/v074/quality-layer-control.json"
    & $mxtEvaluation -Report $mxtControlPath -Archives $mxtControlArchive
    if ($LASTEXITCODE -ne 0) { throw "Layer precision validation failed" }
    $mxtControl = (Get-Content -LiteralPath $mxtControlPath -Raw | ConvertFrom-Json -AsHashtable).results["mxda-layer28"]
    $mxtProfiles += [pscustomobject]@{
        Key = "mxda-layer28"
        Archive = $mxtControlArchive
        BPW = $mxtControl.storage.bpw
        GeometricPPL = [Math]::Sqrt($mxtControl.perplexity.wikitext2.perplexity * $mxtControl.perplexity.c4.perplexity)
    }
}
$mxtBest = $mxtProfiles | Sort-Object GeometricPPL | Select-Object -First 1
$mxtSmall = $mxtProfiles | Where-Object BPW -le 2.85 | Sort-Object GeometricPPL | Select-Object -First 1
$mxtBalanced = $mxtProfiles | Where-Object BPW -le 2.70 | Sort-Object GeometricPPL | Select-Object -First 1
$mxtCompact = "mx7-g24-s4=checkpoints/v073-mx7-g24-s4"
$mxtMMLU = @($mxtBest.Archive, $mxtSmall.Archive, $mxtBalanced.Archive, $mxtCompact) | Select-Object -Unique
$mxtExpanded = @($mxtBest.Archive, $mxtBalanced.Archive, $mxtCompact) | Select-Object -Unique

if (Test-Path -LiteralPath "checkpoints/v072-d6-f11/manifest.json") {
    & $mxtEvaluation -Report results/v072/quality.json -Archives d6-f11=checkpoints/v072-d6-f11 -Tasks mmlu
    if ($LASTEXITCODE -ne 0) { Write-Warning "Vector evaluation is incomplete" }
}

$mxtQatPath = "results/v076/qat.json"
$mxtQatControl = "results/v076/qat-ce.json"
if ((Test-Path -LiteralPath $mxtQatPath) -and !(Test-Path -LiteralPath $mxtQatControl)) {
    $mxtQat = Get-Content -LiteralPath $mxtQatPath -Raw | ConvertFrom-Json -AsHashtable
    if ($mxtQat.status -eq "complete" -and (Get-Item .).PSDrive.Free -gt $mxtQat.export_storage.bytes) {
        & .venv/Scripts/python.exe -u -m benchmarks.model.v076 --tokens 100000 --kl-weight 0 --dev-c4 .cache/recovery/v076-dev-c4.json --destination .cache/v076-q5-g24-ce100k --output $mxtQatControl
        if ($LASTEXITCODE -ne 0) { Write-Warning "The CE-only QAT control is incomplete" }
    }
}
if (Test-Path -LiteralPath $mxtQatPath) {
    $mxtQat = Get-Content -LiteralPath $mxtQatPath -Raw | ConvertFrom-Json -AsHashtable
    if ($mxtQat.status -eq "complete" -and $mxtQat.paired_development['fineweb-held-out'].nll_change -lt 0 -and $mxtQat.paired_development['c4-held-out'].nll_change -lt 0) {
        & $mxtEvaluation -Report results/v076/quality.json -Archives q5-qat100k=checkpoints/v076-q5-g24-100k -Tasks mmlu
        if ($LASTEXITCODE -ne 0) { Write-Warning "The matched QAT evaluation is incomplete" }
    }
}

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$mxtProfiles | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $OutputDirectory "finalist-selection.json")
& $mxtEvaluation -Report (Join-Path $OutputDirectory "quality-final-mmlu.json") -Archives $mxtMMLU -Tasks mmlu -Long -SkipPerplexity
if ($LASTEXITCODE -ne 0) { throw "Matched MMLU and long-context evaluation failed" }

& $mxtEvaluation -Report (Join-Path $OutputDirectory "quality-expanded-perplexity.json") -Archives $mxtExpanded -WindowDirectory $ExtendedWindows -PplWindows 96
if ($LASTEXITCODE -ne 0) { throw "Expanded perplexity evaluation failed" }

& $mxtEvaluation -Report (Join-Path $OutputDirectory "quality-expanded-tasks.json") -Archives $mxtExpanded -Tasks 'arc_challenge,hellaswag,gsm8k,humaneval' -Limit 48 -SkipPerplexity
if ($LASTEXITCODE -ne 0) { throw "Expanded downstream evaluation failed" }

& $mxtEvaluation -Report (Join-Path $OutputDirectory "quality-expanded-mmlu.json") -Archives @($mxtBest.Archive) -Tasks mmlu -Limit 32 -SkipPerplexity
exit $LASTEXITCODE
