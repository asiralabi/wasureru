# Launch the Wasureru Keiretsu Gradio UI.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
& "$PSScriptRoot\.venv\Scripts\python.exe" app.py
