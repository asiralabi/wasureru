# Bundle the project + HF model cache into a self-contained folder for USB
# transfer. Run on the dev machine after the model has finished downloading.
# Output: <project>\bundle\wasureru_keiretsu\ -- copy this whole folder to USB.

$ErrorActionPreference = "Stop"
$proj = $PSScriptRoot
$out = Join-Path $proj "bundle\wasureru_keiretsu"
$modelDir = "models--LiquidAI--LFM2.5-VL-1.6B-GGUF"
$srcCache = Join-Path $env:USERPROFILE ".cache\huggingface\hub\$modelDir"
$dstCache = Join-Path $out "hf_home\hub\$modelDir"

Write-Host "==> Wasureru Keiretsu bundler" -ForegroundColor Cyan
Write-Host "    source: $proj"
Write-Host "    output: $out"

if (Test-Path $out) {
    Write-Host "==> cleaning previous bundle"
    Remove-Item $out -Recurse -Force
}
New-Item -ItemType Directory -Path $out -Force | Out-Null

# 1. copy code (skip .venv, __pycache__, .gradio, bundle, audit log, dataset)
$exclude = @('.venv', '__pycache__', '.gradio', 'bundle',
             'install.log', 'install_torch.log', 'smoke.log', 'download.log')
Write-Host "==> copying source files"
$items = Get-ChildItem -Path $proj -Force | Where-Object {
    -not ($exclude -contains $_.Name)
}
foreach ($it in $items) {
    if ($it.PSIsContainer) {
        Copy-Item -Path $it.FullName -Destination (Join-Path $out $it.Name) -Recurse -Force
    } else {
        Copy-Item -Path $it.FullName -Destination $out -Force
    }
}
# scrub stray __pycache__ + runtime artifacts that landed
Get-ChildItem $out -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
$auditLog = Join-Path $out "data\audit.log"
if (Test-Path $auditLog) { Remove-Item $auditLog -Force }

# 2. copy HF cache (the model)
if (Test-Path $srcCache) {
    Write-Host "==> copying HF model cache (large, takes a few minutes)"
    New-Item -ItemType Directory -Path (Split-Path $dstCache) -Force | Out-Null
    Copy-Item -Path $srcCache -Destination $dstCache -Recurse -Force
    $sz = (Get-ChildItem $dstCache -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
    Write-Host ("    bundled model size: {0:N2} GB" -f $sz) -ForegroundColor Green
} else {
    Write-Host "==> WARNING: model cache not found at $srcCache" -ForegroundColor Yellow
    Write-Host "    bundle will require download on first run on the Ryzen AI laptop."
}

# 3. write a manifest
$manifest = @"
Wasureru Keiretsu bundle
Created: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
Source machine: $env:COMPUTERNAME ($env:PROCESSOR_IDENTIFIER)
Model: LiquidAI/LFM2.5-VL-1.6B-GGUF (Q4_0)
Python target: 3.12
Runtime baseline: llama-cpp-python (LEAP integration)
"@
Set-Content -Path (Join-Path $out "BUNDLE_MANIFEST.txt") -Value $manifest -Encoding UTF8

$totalSz = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("`n==> bundle ready: {0:N2} GB at {1}" -f $totalSz, $out) -ForegroundColor Green
Write-Host "    next: copy the whole 'wasureru_keiretsu' folder to USB."
