# Live-pitch launcher for Wasureru Keiretsu.
#
# Bundles the fast-demo env vars so the Gradio UI is responsive within a
# 5-minute presentation:
#
#   WASURERU_DEMO_N=256          # subsample audits to 256 random samples
#   WASURERU_UNLEARN_N=1024      # unlearn gets 4x more so gradient ascent bites
#   WASURERU_UNLEARN_EPOCHS=3    # three unlearn epochs (healthy_unlearn signal)
#   WASURERU_NARRATOR_FAKE=""    # use the real LFM2.5-VL bundle
#
# Baseline is pre-computed in a background thread at startup, so the user's
# first click on "Run baseline" returns instantly.
#
# Run from the project directory:
#     .\run_demo.ps1

$ErrorActionPreference = "Stop"
$proj = $PSScriptRoot
Set-Location $proj

$env:WASURERU_DEMO_N         = "256"
$env:WASURERU_UNLEARN_N      = "1024"
$env:WASURERU_UNLEARN_EPOCHS = "3"
$env:WASURERU_NARRATOR_FAKE  = ""
$env:PYTHONIOENCODING        = "utf-8"

Write-Host "==> Launching unified site + Gradio demo" -ForegroundColor Cyan
Write-Host "    showcase site:    http://127.0.0.1:7860/"
Write-Host "    full Gradio UI:   http://127.0.0.1:7860/demo"
Write-Host "    JSON API:         http://127.0.0.1:7860/api/{baseline,revoke,describe,state}"
Write-Host "    audits subsample: $($env:WASURERU_DEMO_N)"
Write-Host "    unlearn samples:  $($env:WASURERU_UNLEARN_N)"
Write-Host "    unlearn epochs:   $($env:WASURERU_UNLEARN_EPOCHS)"
Write-Host "    LFM bundle:       auto-detected"
Write-Host "==> ready" -ForegroundColor Green

& "$proj\.venv\Scripts\python.exe" -u app.py
