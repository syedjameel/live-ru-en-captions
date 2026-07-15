"""Two-tier RU->EN translation.

The key move: do NOT run a commit policy on the MT output. Run it on the MT *input*.

asr.py already yields committed Russian that is monotonic and never retracted. Build
translation units out of that, and MT never has to un-say anything -- the output is
stable by construction, with full-sentence context and the best quality the model has.

Why the obvious alternative fails: re-translating the growing partial is close to the
worst case for Russian. `Мы вчера в Москве...` -> "We were in Moscow yesterday.", then
`...были на конференции` arrives and the truth is "We were at a conference in Moscow
yesterday." Russian tolerates verb-final order, marks roles by case so constituents
reorder freely, and has no articles -- so English structure keeps reshuffling until the
clause lands. Grey text that rewrites itself is honest; white text that does is not.

  committed tier (white) : immutable sentence-shaped input -> stable, permanent output
  partial tier   (grey)  : volatile, re-translated, soft-biased toward its own history

Measured (bench/step0_mt.py): 24-29ms per sentence, ~2% of the commit budget. Do not
optimize this; the latency is ASR-bound.
"""

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

from . import cuda_libs

cuda_libs.preload()

import ctranslate2  # noqa: E402
import sentencepiece as spm  # noqa: E402

log = logging.getLogger(__name__)

SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s*$")
CLAUSE_CUT = re.compile(r",\s+(и|но|что|который|которая|которое|потому|поэтому)\b")

FORCE_FLUSH_WORDS = 20   # never let a monologue stall the caption
FORCE_FLUSH_SECONDS = 8.0

# Measured in bench/step0_beta.py over 5 cases x 7 betas. Safe range is 0.05-0.2; at
# >=0.3 the decoder starts silently DROPPING content rather than mangling it -- e.g.
# emitting "We were in Moscow yesterday." for audio that said "...at a conference in
# Moscow yesterday.", which reads perfectly and is simply missing what was said.
# 0.1 sits mid-safe-range. A hard prefix (beta=0) fails the same way. Do not raise this
# without re-running that sweep; fluency is not the thing to test, content retention is.
PREFIX_BIAS_BETA = 0.1


class Translator(Protocol):
    """Swap point: NLLB-200 or an LLM drops in behind this without touching the pipeline."""

    def translate(self, text: str, prefix: Optional[str] = None) -> str: ...


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MT_DIR = MODELS_DIR / "mt_ru_en_ct2"


class OpusMtTranslator:
    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "cuda",
        compute_type: str = "int8_float16",
        beam_size: int = 2,
    ):
        model_dir = model_dir or str(MT_DIR)
        if not (Path(model_dir) / "model.bin").exists():
            raise FileNotFoundError(f"{model_dir} not found. Run ./install.sh")
        # source.spm is Russian, target.spm is English. Decoding output with source.spm
        # silently passes English pieces through with their '▁' markers intact, because
        # they simply are not in the Russian vocab.
        self.sp_src = spm.SentencePieceProcessor(f"{model_dir}/source.spm")
        self.sp_tgt = spm.SentencePieceProcessor(f"{model_dir}/target.spm")
        self.tr = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type)
        self.beam_size = beam_size

    def translate(self, text: str, prefix: Optional[str] = None) -> str:
        text = text.strip()
        if not text:
            return ""
        # The '</s>' is load-bearing. Raw source.spm does not append it, but the model
        # was trained with it, and without a clean end-of-input signal the decoder
        # degenerates into a repetition loop ("Yesterday Yesterday Yesterday..." x300).
        # That looks exactly like a model-quality problem and sends you hunting for a
        # better model instead of a missing token.
        tokens = self.sp_src.encode(text, out_type=str) + ["</s>"]
        kwargs = {"beam_size": self.beam_size}
        if prefix:
            kwargs["target_prefix"] = [self.sp_tgt.encode(prefix, out_type=str)]
            kwargs["prefix_bias_beta"] = PREFIX_BIAS_BETA
        res = self.tr.translate_batch([tokens], **kwargs)
        return self.sp_tgt.decode(res[0].hypotheses[0])


@dataclass
class Caption:
    committed: str = ""   # white, permanent, append-only
    partial: str = ""     # grey, volatile, may reshuffle


class TwoTierTranslator:
    def __init__(self, translator: Optional[Translator] = None):
        self.mt = translator or OpusMtTranslator()
        self.committed_en: List[str] = []
        self._pending_ru = ""      # committed Russian not yet flushed as a sentence
        self._pending_since = time.monotonic()
        self._partial_en = ""
        self._cache: dict[str, str] = {}
        self._last_partial_src = ""
        self._last_partial_at = 0.0

    # -- committed tier ----------------------------------------------------

    def add_committed_ru(self, text: str, vad_boundary: bool = False) -> Optional[str]:
        """Feed committed Russian. Returns newly finalized English, or None."""
        if text:
            self._pending_ru += text
        if not self._pending_ru.strip():
            return None

        if self._should_flush(vad_boundary):
            return self._flush()
        return None

    def _should_flush(self, vad_boundary: bool) -> bool:
        p = self._pending_ru.strip()
        if not p:
            return False
        if SENTENCE_END.search(p):
            return True
        # VAD silence is the sentence boundary for the ~60% of speech Whisper does not
        # punctuate. Without it the caption would stall waiting for a full stop.
        if vad_boundary:
            return True
        if len(p.split()) >= FORCE_FLUSH_WORDS:
            return True
        if time.monotonic() - self._pending_since > FORCE_FLUSH_SECONDS:
            return True
        return False

    def _flush(self) -> Optional[str]:
        src = self._pending_ru.strip()
        if not src:
            return None

        # A force-flush can land mid-clause; cut somewhere defensible if we can.
        if not SENTENCE_END.search(src) and len(src.split()) >= FORCE_FLUSH_WORDS:
            m = None
            for m in CLAUSE_CUT.finditer(src):
                pass  # take the last clause boundary
            if m:
                head, tail = src[: m.start()], src[m.start() :].lstrip(", ")
                if head.strip():
                    self._pending_ru = tail
                    self._pending_since = time.monotonic()
                    return self._translate_final(head.strip())

        self._pending_ru = ""
        self._pending_since = time.monotonic()
        self._partial_en = ""
        return self._translate_final(src)

    def _translate_final(self, src: str) -> str:
        en = self.mt.translate(src).strip()
        if en:
            self.committed_en.append(en)
        return en

    # -- partial tier ------------------------------------------------------

    def update_partial(self, unstable_ru: str) -> str:
        """Re-translate the volatile tail. Reshuffles by design -- grey means the
        sentence's meaning genuinely is not determined yet."""
        src = (self._pending_ru + unstable_ru).strip()
        if not src:
            self._partial_en = ""
            return ""

        now = time.monotonic()
        changed = _word_delta(self._last_partial_src, src)
        if changed < 2 and (now - self._last_partial_at) < 0.4:
            return self._partial_en  # debounce: not enough new evidence to bother

        key = hashlib.md5(src.encode()).hexdigest()
        if key in self._cache:
            self._partial_en = self._cache[key]
            return self._partial_en

        # Soft-bias toward what is already on screen so the grey text does not churn
        # needlessly -- but it can still diverge when the evidence demands it, which is
        # exactly what must happen when a sentence-final verb finally lands.
        self._partial_en = self.mt.translate(src, prefix=self._partial_en or None).strip()
        self._cache[key] = self._partial_en
        if len(self._cache) > 256:
            self._cache.clear()
        self._last_partial_src = src
        self._last_partial_at = now
        return self._partial_en

    def reset_partial(self) -> None:
        """An utterance closed: the grey tier has nothing left to say about it."""
        self._partial_en = ""
        self._last_partial_src = ""
        self._pending_ru = ""
        self._pending_since = time.monotonic()

    # -- output ------------------------------------------------------------

    def caption(self) -> Caption:
        return Caption(committed=" ".join(self.committed_en), partial=self._partial_en)


def _word_delta(a: str, b: str) -> int:
    return abs(len(b.split()) - len(a.split())) if a else len(b.split())
