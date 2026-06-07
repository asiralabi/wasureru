# Three-minute quickstart launcher.
#
# End-to-end CLI pipeline (no UI):
#   load suppliers -> [optional fast head-only train if base.pt missing]
#   -> baseline audits -> unlearn A -> post audits -> chain entry -> cert
#
# Tuned to finish in ~2-3 minutes on the Ryzen AI 5 PRO 340. See
# quickstart.py for the exact subsample tradeoffs.
#
# Run from the project directory:
#     .\quickstart.ps1
#
# Pass -Real to use the LEAP-served LFM2.5-VL bundle for the certificate
# (adds ~3 s). Default is the stub narrator for speed.

param(
    [switch]$Real
)

$ErrorActionPreference = "Stop"
$proj = $PSScriptRoot
Set-Location $proj

$env:WASURERU_DEMO_N         = "64"
$env:WASURERU_UNLEARN_N      = "128"
$env:WASURERU_UNLEARN_EPOCHS = "1"
$env:WASURERU_QUICKSTART     = "1"
$env:PYTHONIOENCODING        = "utf-8"

if ($Real) {
    $env:WASURERU_NARRATOR_FAKE = ""
    Write-Host "==> Quickstart (real LFM2.5-VL narrator)" -ForegroundColor Cyan
} else {
    $env:WASURERU_NARRATOR_FAKE = "1"
    Write-Host "==> Quickstart (stub narrator -- pass -Real for the LEAP bundle)" -ForegroundColor Cyan
}

& "$proj\.venv\Scripts\python.exe" -u quickstart.py
