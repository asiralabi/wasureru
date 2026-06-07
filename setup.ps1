# Wasureru Keiretsu — one-click setup for AMD Ryzen AI laptop.
# Run from the project directory: .\setup.ps1
$ErrorActionPreference = "Stop"
$proj = $PSScriptRoot
Set-Location $proj

Write-Host "==> Wasureru Keiretsu setup" -ForegroundColor Cyan
Write-Host "    project dir: $proj"

# 1. locate or install Python 3.12 via uv
function Ensure-Python312 {
    $py312 = (Get-Command py -ErrorAction SilentlyContinue) -ne $null -and (& py -3.12 --version 2>$null)
    if ($py312) { return "py -3.12" }

    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uv) {
        Write-Host "==> installing uv (one-time)" -ForegroundColor Yellow
        python -m pip install --user uv
    }
    Write-Host "==> uv will provision CPython 3.12"
    return "python -m uv"
}

$pyCmd = Ensure-Python312

# 2. create venv
if (-not (Test-Path "$proj\.venv\Scripts\python.exe")) {
    Write-Host "==> creating venv" -ForegroundColor Cyan
    if ($pyCmd -eq "py -3.12") {
        & py -3.12 -m venv .venv
    } else {
        python -m uv venv --python 3.12 .venv
    }
}

$pyVenv = "$proj\.venv\Scripts\python.exe"

# 3. install requirements (includes llama-cpp-python for LEAP integration)
Write-Host "==> installing requirements" -ForegroundColor Cyan
$pipOk = $true
try {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv pip install --python $pyVenv -r requirements.txt
    } else {
        python -m uv pip install --python $pyVenv -r requirements.txt
    }
    if ($LASTEXITCODE -ne 0) { $pipOk = $false }
} catch {
    $pipOk = $false
}

if (-not $pipOk) {
    Write-Host "==> primary install failed; trying llama-cpp-python prebuilt CPU wheel" -ForegroundColor Yellow
    & $pyVenv -m pip install llama-cpp-python `
        --prefer-binary `
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
    Write-Host "==> retrying remaining requirements" -ForegroundColor Yellow
    & $pyVenv -m pip install -r requirements.txt
}

# 4. sanity check
Write-Host "==> sanity check" -ForegroundColor Cyan
$env:PYTHONIOENCODING = "utf-8"
& $pyVenv -c "import torch, torchvision, gradio, llama_cpp, sklearn; print('deps OK; llama_cpp version', llama_cpp.__version__)"

# 5. dataset check
$mvtec = Join-Path $proj "data\metal_nut"
if (Test-Path (Join-Path $mvtec "test")) {
    Write-Host "==> MVTec metal_nut detected at $mvtec" -ForegroundColor Green
} else {
    Write-Host "==> MVTec metal_nut NOT found at $mvtec" -ForegroundColor Yellow
    Write-Host "    extract MVTec AD's metal_nut/ subset there, then run:"
    Write-Host "    .\.venv\Scripts\python.exe -m data.prepare_suppliers"
}

# 6. pre-warm the LEAP-served LFM2.5-VL GGUF (downloads ~700 MB Q4_0)
Write-Host "==> pre-warming LFM2.5-VL-1.6B-GGUF (Q4_0, ~696 MB)" -ForegroundColor Cyan
$env:WASURERU_NARRATOR_FAKE = ""
& $pyVenv -c @"
from llama_cpp import Llama
print('downloading LFM2.5-VL-1.6B Q4_0 via llama-cpp-python (LEAP path)...')
llm = Llama.from_pretrained(
    repo_id='LiquidAI/LFM2.5-VL-1.6B-GGUF',
    filename='LFM2.5-VL-1.6B-Q4_0.gguf',
    n_ctx=2048,
    verbose=False,
)
print('OK; model cached. Test gen:')
r = llm.create_chat_completion(messages=[{'role':'user','content':'reply OK'}], max_tokens=8)
print(r['choices'][0]['message']['content'])
"@

Write-Host "`n==> setup complete." -ForegroundColor Green
Write-Host "    next: .\run.ps1"
Write-Host "    or:   .\.venv\Scripts\python.exe smoke.py"
