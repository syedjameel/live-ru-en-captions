# One-command install, Windows. EXPERIMENTAL -- neither this script nor the WASAPI
# capture backend has ever been run. Expect to debug.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1
#
# Mirrors install.sh: checks prerequisites, creates a venv, installs pinned deps, fetches
# ~1.9GB of models, converts the translation model, and self-tests the machine.
# Idempotent: safe to re-run, skips whatever is already done.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$ROOT   = $PSScriptRoot
$VENV   = Join-Path $ROOT ".venv"
$MODELS = Join-Path $ROOT "models"

function Step($m) { Write-Host "`n==> $m" -ForegroundColor White }
function Ok($m)   { Write-Host "  ok   $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  warn $m" -ForegroundColor Yellow }
function Die($m)  { Write-Host "  FAIL $m" -ForegroundColor Red; exit 1 }

Write-Host "`nWindows support is EXPERIMENTAL and has never been run on real hardware." -ForegroundColor Yellow
Write-Host "If captions never appear, see the checklist at the bottom of src/capture/wasapi.py.`n" -ForegroundColor Yellow

# ------------------------------------------------------------- prerequisites
# Checked up front so a missing tool costs a message rather than a stack trace two
# gigabytes into a download.
Step "checking prerequisites"

if (-not $IsWindows -and $env:OS -ne "Windows_NT") { Die "this script is for Windows; use ./install.sh on Linux" }
Ok "windows $([System.Environment]::OSVersion.Version)"

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { Die "python not found. Install Python 3.10+ from python.org (tick 'Add to PATH')." }
$pyver = (& python -c "import sys;print('%d.%d'%sys.version_info[:2])")
if ([version]$pyver -lt [version]"3.10") { Die "python $pyver is too old; 3.10+ required" }
Ok "python $pyver"

# tkinter ships with python.org builds but not every distribution of it.
& python -c "import tkinter" 2>$null
if ($LASTEXITCODE -ne 0) { Die "tkinter missing. Reinstall Python from python.org with 'tcl/tk and IDLE' ticked." }
Ok "tkinter"

$nv = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nv) {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1)
    Ok "gpu: $gpu"
} else {
    Warn "no NVIDIA GPU detected - it will fall back to CPU and be far too slow for live use"
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Step "installing uv"
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Die "uv install failed; see https://astral.sh/uv" }
Ok "uv $((& uv --version).Split(' ')[1])"

# --------------------------------------------------------------------- deps
Step "creating venv and installing pinned dependencies"
if (-not (Test-Path $VENV)) { & uv venv --python 3.10 $VENV | Out-Null }
$VPY = Join-Path $VENV "Scripts\python.exe"
& uv pip install --python $VPY -q -r requirements.txt
& uv pip install --python $VPY -q -r requirements-windows.txt
Ok "runtime deps installed (pinned; PyAudioWPatch + soxr for WASAPI)"

# ------------------------------------------------------------------ models
New-Item -ItemType Directory -Force -Path $MODELS | Out-Null

Step "fetching VAD model (2.3MB)"
$vad = Join-Path $MODELS "silero_vad.onnx"
if (Test-Path $vad) {
    Ok "silero_vad.onnx already present"
} else {
    # The .onnx alone, not the pip package: its wrapper imports torchaudio -> torch, and
    # this file is all we ever wanted.
    Invoke-WebRequest -Uri "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" -OutFile $vad
    Ok "silero_vad.onnx"
}

Step "building translation model (~250MB)"
$mt = Join-Path $MODELS "mt_ru_en_ct2"
if (Test-Path (Join-Path $mt "model.bin")) {
    Ok "mt_ru_en_ct2 already built"
} else {
    Write-Host "  installing torch+transformers temporarily (conversion only, removed after)"
    & uv pip install --python $VPY -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
    & uv pip install --python $VPY -q transformers==5.13.1

    # opus-mt-tc-big-zle-en, NOT the obvious opus-mt-ru-en: 41.6 vs 31.4 BLEU on
    # newstest2019 ru-en. (opus-mt-tc-big-ru-en does not exist; the big model is only
    # reachable through the East-Slavic "zle" group.)
    Write-Host "  converting Helsinki-NLP/opus-mt-tc-big-zle-en to CTranslate2 int8_float16"
    & (Join-Path $VENV "Scripts\ct2-transformers-converter.exe") `
        --model Helsinki-NLP/opus-mt-tc-big-zle-en `
        --output_dir $mt --quantization int8_float16 --force 2>$null
    if (-not (Test-Path (Join-Path $mt "model.bin"))) { Die "MT conversion failed" }

    # The converter does not copy the SentencePiece models, and without them the tokenizer
    # silently emits raw '_' pieces instead of English.
    foreach ($f in @("source.spm", "target.spm")) {
        Invoke-WebRequest -Uri "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-zle-en/resolve/main/$f" -OutFile (Join-Path $mt $f)
    }
    Ok "mt_ru_en_ct2"
    Write-Host "  removing build-only deps"
    & uv pip uninstall --python $VPY -q torch transformers 2>$null
}

Step "installing the app"
& uv pip install --python $VPY -q -e . --no-deps
$EXE = Join-Path $VENV "Scripts\ru-en-captions.exe"
Ok "ru-en-captions -> $EXE"

Step "start menu shortcut"
$sm = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\RU-EN Captions.lnk"
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($sm)
$lnk.TargetPath = $EXE
$lnk.Arguments = "--gui"
$lnk.WorkingDirectory = $ROOT
$lnk.Description = "Live English captions for whatever is playing on this machine"
$lnk.Save()
Ok "`"RU-EN Captions`" added to the Start Menu"

# -------------------------------------------------------------------- verify
Step "self-test (downloads the ~1.6GB ASR model on first run)"
& $EXE --selftest
if ($LASTEXITCODE -ne 0) {
    Warn "self-test failed. On Windows this is EXPECTED to need debugging -- the WASAPI"
    Warn "backend has never been run. Start with the checklist in src/capture/wasapi.py:"
    Warn "  'loopback capture' must report ~64000 bytes in 2s. Anything else is a bug."
    exit 1
}

Write-Host @"

  Run it:

      Start Menu  ->  "RU-EN Captions"
      $EXE --gui
      $EXE --overlay

"@
