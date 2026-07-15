"""Synchronous pipeline core: audio frames in, caption updates out.

Threading lives in main.py; this stays sequential so it can be driven from a wav file
and tested deterministically.

The important design point is the two tiers come from DIFFERENT ASR passes:

  grey  = LocalAgreement's running hypothesis, translated. Fast, provisional, ~1s.
  white = the completed utterance re-transcribed in ONE clean pass, translated.

Why re-transcribe: the English caption only ever flushes at a VAD boundary / sentence
end anyway, and at that instant the utterance is complete -- so we have all the context
offline Whisper would have had for that sentence. Reading the finished sentence once
beats stitching together fragments that were each decoded without their right-hand
context. It costs one extra transcribe per utterance and zero caption latency, because
we were already waiting for that boundary.

Measured on 60s of real Russian, retention vs an offline whole-file transcribe:
    incremental fragments        86.7%
    final pass, no prompt        92.9%   (short utterances decoded alone lose context:
                                          a 2.6s clip became "в школе" not "в шкале")
    final pass + prompt          94.7%   <- this
The residue is mostly the first utterance, which by definition has no prior context to
prompt with. That part is irreducible: you cannot condition on words nobody has said yet.
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .asr import (
    AsrConfig,
    StreamingAsr,
    is_hallucination,
    strip_hallucinations,
    words_text,
)
from .translate import TwoTierTranslator
from .vad import FRAME_SAMPLES, RATE, SileroOnnx, VadGate, speech_ratio

log = logging.getLogger(__name__)

MAX_UTTERANCE_S = 25.0     # hard cap; Whisper truncates past 30s
FORCE_FLUSH_S = 8.0        # never let a pauseless monologue stall the white caption
PROMPT_CHARS = 200


@dataclass
class Update:
    partial_en: str = ""
    committed_en: str = ""     # non-empty only when an utterance finalized
    final_ru: str = ""
    asr_s: float = 0.0
    mt_s: float = 0.0
    final_s: float = 0.0


class Pipeline:
    def __init__(
        self,
        asr_cfg: Optional[AsrConfig] = None,
        translator=None,
        vad_model: Optional[SileroOnnx] = None,
    ):
        vm = vad_model or SileroOnnx()
        self.gate = VadGate(model=SileroOnnx())
        self.asr = StreamingAsr(asr_cfg or AsrConfig(), vad_gate=lambda b: speech_ratio(b, vm))
        self.tt = TwoTierTranslator(translator)

        self._utterance = np.empty(0, dtype=np.float32)  # audio since last flush
        self._pending = np.empty(0, dtype=np.float32)    # audio since last ASR update
        self._recent_ru: List[str] = []                  # context for the final pass
        self._had_speech = False                         # any speech in this utterance?
        self._speech_end_at = 0                          # sample idx where speech stopped
        self.utterances = 0
        self.truncated_utterances = 0
        self.hallucinations_cut = 0

    def push(self, frame: np.ndarray) -> Optional[Update]:
        """Feed exactly FRAME_SAMPLES. Returns an Update when something changed."""
        self._utterance = np.concatenate([self._utterance, frame])
        self._pending = np.concatenate([self._pending, frame])

        ev = self.gate.push(frame)
        if ev is not None and ev.kind == "speech_start":
            self._had_speech = True
        elif ev is not None and ev.kind == "speech_end":
            # Remember where speech actually stopped. The boundary fires ~500ms later,
            # and everything between is silence we must NOT hand to Whisper.
            self._speech_end_at = len(self._utterance)
        boundary = ev is not None and ev.kind == "boundary"

        # Stall and length are measured in STREAM time (audio accumulated), not wall
        # time. Wall time happens to match live, but it makes the pipeline's behaviour
        # depend on how fast the machine happens to run -- which is untestable offline
        # and would drift under load.
        utt_s = len(self._utterance) / RATE
        stalled = utt_s > FORCE_FLUSH_S and not self.gate.in_speech
        overlong = utt_s > MAX_UTTERANCE_S

        # An utterance with no speech in it must never reach Whisper. Live testing had
        # us flushing every 8s of silence and Whisper duly inventing "Продолжение
        # следует..." each time -- caught by the blocklist, which is the LAST line of
        # defence doing a job the FIRST one should have. Drop silent audio instead.
        if not self._had_speech:
            if utt_s > FORCE_FLUSH_S:
                self._utterance = np.empty(0, dtype=np.float32)
            if not len(self._pending) >= self.asr.cfg.min_chunk * RATE:
                return None

        flush = self._had_speech and (boundary or stalled or overlong)
        if overlong and not boundary and self._had_speech:
            self.truncated_utterances += 1
            log.warning("utterance exceeded %.0fs with no pause; forcing", MAX_UTTERANCE_S)

        if not flush and len(self._pending) < self.asr.cfg.min_chunk * RATE:
            return None

        upd = Update()

        # -- grey: running hypothesis, fast and provisional
        self.asr.insert_audio(self._pending)
        self._pending = np.empty(0, dtype=np.float32)
        res = self.asr.process(force_commit=flush)
        upd.asr_s = res.inference_s

        if not res.skipped_silence:
            running = words_text(self.asr.hyp.committed) + words_text(res.partial)
            # The grey tier needs this too: a hallucinated credit line rendered as
            # "Continued should..." before this existed. Provisional text is still text
            # on screen. Strip the artifact, keep the real words around it -- dropping
            # the whole string threw away live speech in the mixed case.
            if is_hallucination(running):
                self.hallucinations_cut += 1
                running = strip_hallucinations(running)
            if running.strip():
                t0 = time.perf_counter()
                upd.partial_en = self.tt.update_partial(running)
                upd.mt_s = time.perf_counter() - t0

        # -- white: re-read the finished utterance in one clean pass
        if flush:
            upd = self._finalize(upd)

        return upd

    def flush(self) -> Optional[Update]:
        """Finalize whatever is buffered without waiting for a boundary.

        Live this is only for shutdown -- a meeting has no end-of-file, so the next pause
        always flushes. Offline it matters: without it the trailing utterance is simply
        never emitted (worth ~3.5 points of retention on a 60s clip).
        """
        if not self._had_speech:
            return None
        if len(self._pending):
            self.asr.insert_audio(self._pending)
            self._pending = np.empty(0, dtype=np.float32)
            self.asr.process(force_commit=True)
        if len(self._utterance) < int(0.3 * RATE):
            return None
        return self._finalize(Update())

    def _finalize(self, upd: Update) -> Update:
        audio = self._utterance

        # Trim trailing silence at the source rather than filtering its consequences.
        # The utterance runs to the VAD boundary, which is ~500ms past where speech
        # actually stopped; handing Whisper that tail is what makes it hallucinate a
        # subtitler's sign-off. Keep a small margin so the last word is not clipped.
        if self._speech_end_at:
            keep = min(len(audio), self._speech_end_at + int(0.2 * RATE))
            if keep >= int(0.3 * RATE):
                audio = audio[:keep]

        self._utterance = np.empty(0, dtype=np.float32)
        self._had_speech = False
        self._speech_end_at = 0

        if len(audio) < int(0.3 * RATE):
            return upd

        t0 = time.perf_counter()
        ru = self._final_transcribe(audio)
        upd.final_s = time.perf_counter() - t0
        if not ru.strip():
            return upd

        upd.final_ru = ru
        self._recent_ru.append(ru)
        if len(self._recent_ru) > 6:
            self._recent_ru.pop(0)

        t0 = time.perf_counter()
        en = self.tt.mt.translate(ru.strip()).strip()
        upd.mt_s += time.perf_counter() - t0
        if en:
            self.tt.committed_en.append(en)
            upd.committed_en = en
        self.utterances += 1

        # The utterance is closed: reset the running hypothesis and its audio so the next
        # one starts clean and the buffer cannot creep toward Whisper's 30s cliff.
        #
        # Deliberately NOT self.gate.reset(): Silero is a continuous stream detector with
        # recurrent state, and clearing it mid-conversation throws away the acoustic
        # context it needs to catch the next speech onset. Resetting it here cost ~3.5
        # points of retention (94.7% -> 91.2%) by mangling boundary detection.
        self.tt.reset_partial()
        self.asr.reset()
        return upd

    def _final_transcribe(self, audio: np.ndarray) -> str:
        # The prompt is what separates 92.9% from 94.7%: without it a short utterance is
        # decoded in isolation and mishears ("в школе" for "в шкале"). It hands back some
        # of the cross-utterance context that offline gets for free.
        prompt = " ".join(self._recent_ru)[-PROMPT_CHARS:] or None
        segs, _ = self.asr.model.transcribe(
            audio,
            language="ru",
            beam_size=self.asr.cfg.beam_size,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        from .asr import is_hallucination

        text = " ".join(s.text.strip() for s in segs)
        if is_hallucination(text):
            self.hallucinations_cut += 1
            kept = strip_hallucinations(text)
            log.warning("cut hallucination from final pass; kept %r", kept[:60])
            return kept
        return text

    def caption(self):
        return self.tt.caption()
