#!/usr/bin/env bash
#
# One-command install.
#
#   ./install.sh
#
# Creates a venv, installs pinned deps, fetches ~1.9GB of models, converts the
# translation model, and self-tests the machine. Idempotent: safe to re-run, and it skips
# whatever is already done.
#
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
VENV="$ROOT/.venv"
MODELS="$ROOT/models"
PY=3.10

r() { printf '\033[0m'; }
info() { printf '\033[2m  %s\033[0m\n' "$*"; }
step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m   %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m %s\n' "$*"; }
die()  { printf '  \033[31mFAIL\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- prerequisites
# Check everything up front and fail with the fix, rather than dying halfway through a
# 2GB download with a stack trace.
step "checking prerequisites"

[ "$(uname -s)" = "Linux" ] || die "Linux only: capture uses PulseAudio's parec.
       macOS/Windows would need a different capture backend (BlackHole / WASAPI loopback)."
ok "linux $(uname -r)"

MISSING=()
command -v parec >/dev/null || MISSING+=(parec)
command -v pactl >/dev/null || MISSING+=(pactl)
if [ ${#MISSING[@]} -gt 0 ]; then
    die "missing: ${MISSING[*]}
       Install with:  sudo apt install pulseaudio-utils"
fi
ok "pulseaudio tools (parec, pactl)"

command -v curl >/dev/null || die "curl not found:  sudo apt install curl"

if ! pactl info >/dev/null 2>&1; then
    die "no PulseAudio/PipeWire server reachable.
       If you are on a headless box or in a container, there is no audio to capture."
fi
ok "audio server: $(pactl info | sed -n 's/^Server Name: //p')"

if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    ok "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
else
    warn "no NVIDIA GPU detected - it will fall back to CPU and be far too slow for live use"
fi

# uv, because python3-venv is frequently absent and needs sudo to install, whereas uv
# ships its own and needs nothing.
if ! command -v uv >/dev/null; then
    step "installing uv (python3-venv needs sudo; uv does not)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null || die "uv install failed; see https://astral.sh/uv"
ok "uv $(uv --version | awk '{print $2}')"

# ---------------------------------------------------------------------- deps
step "creating venv and installing pinned dependencies"
[ -d "$VENV" ] || uv venv --python "$PY" "$VENV" >/dev/null
VPY="$VENV/bin/python"
VENV_PATH="$VENV" uv pip install --python "$VPY" -q -r requirements.txt
ok "runtime deps installed (pinned - see requirements.txt)"

# ------------------------------------------------------------------- models
mkdir -p "$MODELS"

step "fetching VAD model (2.3MB)"
if [ -f "$MODELS/silero_vad.onnx" ]; then
    ok "silero_vad.onnx already present"
else
    curl -sSL -o "$MODELS/silero_vad.onnx" \
      "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
    # The .onnx alone, not the pip package: its wrapper imports torchaudio -> torch, and
    # the file is all we ever needed.
    ok "silero_vad.onnx ($(du -h "$MODELS/silero_vad.onnx" | cut -f1))"
fi

step "building translation model (~250MB)"
if [ -f "$MODELS/mt_ru_en_ct2/model.bin" ]; then
    ok "mt_ru_en_ct2 already built"
else
    info "installing torch+transformers temporarily (conversion only, removed after)"
    VENV_PATH="$VENV" uv pip install --python "$VPY" -q \
        torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
    VENV_PATH="$VENV" uv pip install --python "$VPY" -q transformers==5.13.1

    # opus-mt-tc-big-zle-en, NOT the obvious opus-mt-ru-en: 41.6 vs 31.4 BLEU on
    # newstest2019 ru-en. (There is no opus-mt-tc-big-ru-en; the big model is only
    # reachable through the East-Slavic "zle" group.)
    info "converting Helsinki-NLP/opus-mt-tc-big-zle-en to CTranslate2 int8_float16"
    "$VENV/bin/ct2-transformers-converter" \
        --model Helsinki-NLP/opus-mt-tc-big-zle-en \
        --output_dir "$MODELS/mt_ru_en_ct2" \
        --quantization int8_float16 --force >/dev/null 2>&1 \
        || die "MT conversion failed"

    # The converter does not copy the SentencePiece models, and without them the
    # tokenizer silently emits raw '▁' pieces.
    for f in source.spm target.spm; do
        curl -sSL -o "$MODELS/mt_ru_en_ct2/$f" \
          "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-zle-en/resolve/main/$f" \
          || die "could not fetch $f"
    done
    ok "mt_ru_en_ct2 ($(du -sh "$MODELS/mt_ru_en_ct2" | cut -f1))"

    info "removing build-only deps"
    VENV_PATH="$VENV" uv pip uninstall --python "$VPY" -q torch transformers >/dev/null 2>&1 || true
fi

step "installing the app"
VENV_PATH="$VENV" uv pip install --python "$VPY" -q -e . --no-deps
ok "ru-en-captions -> $VENV/bin/ru-en-captions"

# A .desktop entry must carry absolute paths, and those differ per machine -- so it is
# generated here rather than shipped pre-broken.
step "desktop launcher"
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS"
sed -e "s|@VENV@|$VENV|g" -e "s|@ROOT@|$ROOT|g" \
    "$ROOT/desktop/ru-en-captions.desktop.in" > "$APPS/ru-en-captions.desktop"
chmod +x "$APPS/ru-en-captions.desktop"
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true
ok "\"RU→EN Captions\" added to your app grid"

# -------------------------------------------------------------------- verify
step "self-test (downloads the ~1.6GB ASR model on first run)"
"$VENV/bin/ru-en-captions" --selftest || die "self-test failed - see above"

cat <<EOF

  Run it:

      Apps menu  ->  "RU→EN Captions"          (no terminal needed)
      $VENV/bin/ru-en-captions --gui           (same thing)
      $VENV/bin/ru-en-captions --overlay       (terminal + caption bar)

EOF
