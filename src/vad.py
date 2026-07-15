"""Silero VAD gate, driven through onnxruntime directly.

We deliberately do not use the `silero_vad` package's Python wrapper: it imports
torchaudio, which drags torch into the runtime. Torch is only needed to convert the MT
model to CTranslate2 once, offline -- nothing at runtime wants it, and the CUDA-vs-CPU
wheel skew between torch and torchaudio is a recurring mess. We only borrow the .onnx
file the package ships. ~2MB, CPU, <1ms/frame, and it leaves the GPU entirely to Whisper.

Two jobs, and the second is the one people forget:

  1. Gate the ASR. Whisper hallucinates on silence -- in Russian it emits things like
     "Субтитры сделал DimaTorzok", a real subtitler's sign-off that leaked in via
     uncleaned YouTube subtitles. If we never hand it a silent buffer, that whole class
     of failure disappears at zero cost.

  2. Supply sentence boundaries. A speech->silence transition is a free, high-confidence
     end-of-utterance: it force-commits the partial, flushes the buffer, and hands the
     translator a whole sentence instead of a fragment. It is also the resync point that
     stops latency drifting upward -- meetings are 40-60% silence, so every pause resets
     accumulated lag to zero.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

log = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

RATE = 16000
FRAME_SAMPLES = 512          # hard Silero requirement at 16kHz: exactly 512, not 480/1024
CONTEXT_SAMPLES = 64         # prepended to each frame; see SileroOnnx docstring
FRAME_MS = FRAME_SAMPLES / RATE * 1000  # 32ms

SPEECH_THRESHOLD = 0.5
SILENCE_COMMIT_MS = 500      # silence >= this => utterance boundary
MIN_SPEECH_MS = 128          # ignore blips (keyboard clicks, comfort noise)


def _model_path() -> str:
    """Locate the bundled Silero ONNX model.

    install.sh downloads the 2.3MB .onnx straight from the silero-vad repo. We
    deliberately do NOT depend on the silero-vad pip package: its Python wrapper imports
    torchaudio and therefore torch, and all we ever wanted was this one file.
    """
    env = os.environ.get("SILERO_VAD_ONNX")
    if env and os.path.exists(env):
        return env
    p = MODELS_DIR / "silero_vad.onnx"
    if p.exists():
        return str(p)
    raise FileNotFoundError(
        f"{p} not found. Run ./install.sh, or set SILERO_VAD_ONNX to a silero_vad.onnx."
    )


@dataclass
class VadEvent:
    kind: str          # "speech_start" | "speech_end" | "boundary"
    at_sample: int     # absolute sample index in the stream


class SileroOnnx:
    """Minimal stateful wrapper: one frame in, speech probability out.

    The 512-sample frame size is necessary but not sufficient. The ONNX graph actually
    consumes 576 samples: a 64-sample context carried over from the previous frame, then
    the 512 new ones. Feed it a bare 512 and it returns ~0.001 for everything -- no error,
    no warning, just a VAD that never fires. (Verified: on a clean Russian lecture that
    Whisper transcribes at language_probability 1.0, the context-less call peaked at
    p=0.118 across 60s; with context it behaves correctly.)
    """

    def __init__(self, path: Optional[str] = None):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1  # single frame at a time; threads only add overhead
        self.sess = ort.InferenceSession(
            path or _model_path(), opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate(
            [self._context, frame.reshape(1, -1).astype(np.float32)], axis=1
        )
        out, self._state = self.sess.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -CONTEXT_SAMPLES:]
        return float(out[0][0])


class VadGate:
    def __init__(
        self,
        threshold: float = SPEECH_THRESHOLD,
        silence_commit_ms: int = SILENCE_COMMIT_MS,
        model: Optional[SileroOnnx] = None,
    ):
        self.model = model or SileroOnnx()
        self.threshold = threshold
        self.silence_commit_frames = max(1, int(silence_commit_ms / FRAME_MS))
        self.min_speech_frames = max(1, int(MIN_SPEECH_MS / FRAME_MS))

        self._in_speech = False
        self._silence_run = 0
        self._speech_run = 0
        self._pos = 0
        self._boundary_emitted = True  # nothing to commit before any speech

    def reset(self) -> None:
        self.model.reset()
        self._in_speech = False
        self._silence_run = 0
        self._speech_run = 0
        self._boundary_emitted = True

    def push(self, frame: np.ndarray) -> Optional[VadEvent]:
        """Feed exactly FRAME_SAMPLES. Returns an event, or None."""
        if len(frame) != FRAME_SAMPLES:
            raise ValueError(f"Silero needs exactly {FRAME_SAMPLES} samples, got {len(frame)}")

        prob = self.model(frame)
        self._pos += FRAME_SAMPLES
        is_speech = prob >= self.threshold

        if is_speech:
            self._speech_run += 1
            self._silence_run = 0
            if not self._in_speech and self._speech_run >= self.min_speech_frames:
                self._in_speech = True
                self._boundary_emitted = False
                return VadEvent("speech_start", self._pos)
            return None

        self._silence_run += 1
        self._speech_run = 0
        if self._in_speech:
            self._in_speech = False
            return VadEvent("speech_end", self._pos)
        # Boundary fires once per silence gap, after it is long enough to trust.
        if not self._boundary_emitted and self._silence_run >= self.silence_commit_frames:
            self._boundary_emitted = True
            return VadEvent("boundary", self._pos)
        return None

    @property
    def in_speech(self) -> bool:
        return self._in_speech


def speech_ratio(audio: np.ndarray, model: Optional[SileroOnnx] = None) -> float:
    """Fraction of frames containing speech. The ASR gate: 0.0 => never call Whisper.

    This is the single highest-value anti-hallucination layer. If Whisper is never
    handed a silent buffer, it cannot invent a subtitler's credit line for one.
    """
    m = model or SileroOnnx()
    m.reset()
    n = speech = 0
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        n += 1
        if m(audio[i : i + FRAME_SAMPLES]) >= SPEECH_THRESHOLD:
            speech += 1
    return speech / n if n else 0.0
