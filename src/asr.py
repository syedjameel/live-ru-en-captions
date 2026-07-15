"""Streaming Russian ASR: faster-whisper + LocalAgreement-2.

The commit policy in one sentence: re-transcribe the whole buffer every update, and
commit the longest common prefix of the two most recent hypotheses.

Why that works: Whisper flip-flops on the last few words of a buffer because it is
guessing at a truncated utterance. Those same words settle once the following audio
arrives. A word that survives being re-decoded WITH more right-hand context is a word
that is not going to change, so one confirmation is enough to lock it in.

That maps 1:1 onto the two-tier UI, which is the whole reason to pick this policy:
committed text is append-only and never redrawn; the partial is one mutable span. The
renderer never has to un-draw anything, so captions read calmly instead of flickering.

Measured on a 3060 Laptop (bench/step0_asr.py, 60s of real Russian speech):
  15s buffer, beam 5 -> 0.466s per update, against a 1.0s min_chunk budget (RTF ~0.47)
  2s -> 20s buffer costs only 1.63x, confirming encoder cost dominates and is ~flat.
That headroom is why beam 5 is affordable here; the original plan assumed beam 1.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import numpy as np

from . import cuda_libs

cuda_libs.preload()  # must precede faster_whisper's ctranslate2 import

from faster_whisper import WhisperModel  # noqa: E402

log = logging.getLogger(__name__)

RATE = 16000

# Whisper invents these on NON-SPEECH audio. They are artifacts of uncleaned YouTube
# subtitles in the training data -- "DimaTorzok" is a real subtitler's sign-off, so the
# model learned that non-speech at the end of a video is followed by a credit line.
#
# This is NOT only a silence problem, which is what the design originally assumed.
# Measured on this model: drill-like, engine-like, wind-like noise AND pure silence all
# produce a credit line, and in every case Whisper reports no_speech_prob=0.000 with
# avg_logprob≈-0.2 -- i.e. maximally confident about text it invented from nothing.
# So `no_speech_threshold` / `log_prob_threshold` DO NOT catch this; do not bother tuning
# them for it. Silero correctly scores all four as 0.000 speech, so the VAD gate stops
# the pure cases -- but when someone talks NEAR a drill the gate legitimately opens and
# Whisper appends a credit line to their real words. That mixed case is what this list is
# for, and it is why stripping (not dropping) matters.
#
# Entries must be phrases that are NEVER plausible in a real meeting. Deliberately absent:
#   "спасибо за внимание"  - "thank you for your attention", ends half of all presentations
#   "добро пожаловать"     - "welcome"
#   "корректор"            - an ordinary word
# Blocking those would delete real speech, which is worse than the artifact they'd catch.
# Shorter forms are included so a still-growing partial is caught before it completes:
# "сделал DimaTorzok" reached the screen live because only the full phrase matched. The
# bare tokens are safe to block precisely because they are nonsense no Russian speaker
# will ever utter -- unlike "спасибо" or "продолжение", which are ordinary words.
HALLUCINATIONS = [
    "субтитры сделал dimatorzok",
    "субтитры делал dimatorzok",
    "субтитры создавал dimatorzok",
    "субтитры сделал димасторзок",
    "субтитры создавал димасторзок",
    "сделал dimatorzok",
    "делал dimatorzok",
    "создавал dimatorzok",
    "сделал димасторзок",
    "создавал димасторзок",
    "dimatorzok",
    "димасторзок",
    "редактор субтитров",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "подпишись на канал",
    "игорь негода",
    "все права защищены",
]

# Word-tuple form, for cutting a phrase out of a word sequence while keeping the real
# speech either side of it.
#
# Sorted LONGEST FIRST, which is load-bearing: strip the bare "dimatorzok" first and
# "субтитры сделал dimatorzok" can never match afterwards, leaving "Субтитры сделал"
# stranded on screen. Longest-first means the most specific phrase always wins, and the
# order of the literal above stops mattering.
_HALLUCINATION_TOKENS = sorted(
    (tuple(h.split()) for h in HALLUCINATIONS), key=len, reverse=True
)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+", re.UNICODE)


def _normalize(text: str) -> str:
    # Collapse whitespace too: Whisper's spacing between decodes is not stable, and a
    # blocklist entry must not be defeated by a doubled space.
    return _SPACE.sub(" ", _PUNCT.sub("", text.lower())).strip()


def is_hallucination(text: str) -> bool:
    """True if `text` contains a known artifact. Says nothing about the rest of it."""
    n = _normalize(text)
    if not n:
        return False
    return any(h in n for h in HALLUCINATIONS)


def strip_hallucinations(text: str) -> str:
    """Remove known artifacts, KEEPING any real speech around them.

    The mixed case is the one that matters and the one that bites: Whisper appends a
    credit line to real words when non-speech noise follows them, e.g.
    "Все закрутил, ветер очень сильный сегодня Продолжение следует". Treating that as a
    hallucination and dropping it deletes the sentence someone actually said -- fluent
    output, missing content, no error anywhere. Cut out only the artifact.
    """
    if not text.strip():
        return text
    out = text
    # _HALLUCINATION_TOKENS is longest-first; that ordering matters here for the same
    # reason it does in the word path (see its definition).
    for phrase in _HALLUCINATION_TOKENS:
        # Tolerate the punctuation/casing Whisper sprinkles between and after the words.
        pattern = r"[\s,.\-–—…]*".join(re.escape(w) for w in phrase)
        out = re.sub(pattern + r"[\s.…!?]*", " ", out, flags=re.IGNORECASE | re.UNICODE)
    return _SPACE.sub(" ", out).strip()


def strip_hallucination_words(words: List["Word"]) -> Tuple[List["Word"], int]:
    """Word-level equivalent of strip_hallucinations. Returns (kept, n_removed)."""
    if not words:
        return words, 0
    keys = [w.key for w in words]
    drop: set = set()
    for phrase in _HALLUCINATION_TOKENS:
        n = len(phrase)
        if not n:
            continue
        for i in range(len(keys) - n + 1):
            if tuple(keys[i : i + n]) == phrase:
                drop.update(range(i, i + n))
    if not drop:
        return words, 0
    return [w for i, w in enumerate(words) if i not in drop], len(drop)


@dataclass
class Word:
    start: float   # absolute stream seconds
    end: float
    text: str

    @property
    def key(self) -> str:
        """Identity for agreement. Compare on normalized text so that punctuation or
        casing churn between updates does not block an otherwise-stable word."""
        return _normalize(self.text)


class HypothesisBuffer:
    """LocalAgreement-2 bookkeeping. Pure logic, no model -- so it can be unit-tested
    without a GPU, which matters because this is the part that is easy to get subtly
    wrong and hard to notice."""

    # Allow timestamp wobble, reject genuine resurrection. Measured on ru_test.wav:
    # real garbling jumped back 3.7s, while legitimate wobble reached 0.6s and was being
    # rejected at 0.5 (losing "35 это"). 1.0s separates the two cleanly.
    STALE_TOLERANCE = 1.0

    def __init__(self):
        self.committed: List[Word] = []
        self.prev_tail: List[Word] = []   # last update's uncommitted tail
        self.last_committed_time = 0.0
        self.stale_dropped = 0

    def _commit(self, words: List[Word]) -> List[Word]:
        """The one and only place words become committed.

        Enforces the append-only contract here rather than trusting each caller: a
        re-decode can resurrect a word from seconds earlier (observed: "что..." at
        15.46s committing after "Якутии," at 19.18s, garbling the transcript). Words
        that jump backwards by more than wobble are already-said material, so drop them.
        last_committed_time only ever moves forward.
        """
        out: List[Word] = []
        for w in words:
            if self.committed and w.start < self.committed[-1].start - self.STALE_TOLERANCE:
                self.stale_dropped += 1
                log.debug("dropped stale commit %r @%.2fs", w.text.strip(), w.start)
                continue
            self.committed.append(w)
            self.last_committed_time = max(self.last_committed_time, w.end)
            out.append(w)
        return out

    def insert(self, words: List[Word]) -> None:
        """Stage a fresh hypothesis, dropping the part already committed.

        Filter on the word's END, not its START. A word is already committed if it ends
        before the commit point, and that is robust to Whisper re-timing the word's
        onset between decodes.

        Filtering on start (with a small tolerance) is the obvious approach and it is
        subtly wrong: Whisper's word timestamps wobble by more than 100ms between
        decodes, so a word whose start happens to drift earlier is discarded *before*
        agreement is ever checked -- and it never comes back. Observed live: both the
        new hypothesis and prev_tail agreed on "шкале", but the start-based filter had
        already removed it, so it silently vanished from an otherwise fluent transcript.
        Silent content loss is the worst failure mode this system has.
        """
        # The margin must stay below the duration of the shortest real word. Russian
        # function words ("в", "и", "не") run ~0.1s, so a 0.1s margin silently ate them:
        # "будет в знаменателе" committed as "будет знаменателе". Keep it tiny and let
        # the n-gram check below catch anything that leaks through.
        new = [w for w in words if w.end > self.last_committed_time + 0.02]

        # Backstop for a word straddling the commit point: if the tail of committed
        # reappears as the head of this hypothesis, strip it rather than emit it twice.
        if new and self.committed:
            for n in range(min(len(self.committed), len(new), 5), 0, -1):
                if [w.key for w in self.committed[-n:]] == [w.key for w in new[:n]]:
                    new = new[n:]
                    break
        self._new = new

    def flush(self) -> List[Word]:
        """Commit the longest common prefix of this hypothesis and the previous one."""
        agreed: List[Word] = []
        new = getattr(self, "_new", [])
        while new and self.prev_tail:
            if new[0].key and new[0].key == self.prev_tail[0].key:
                agreed.append(new.pop(0))
                self.prev_tail.pop(0)
            else:
                break
        self.prev_tail = new
        self._new = []
        return self._commit(agreed)

    def force_flush(self) -> List[Word]:
        """Commit the tail without waiting for agreement.

        Used at a VAD boundary: the utterance is over, so no more right-hand context is
        coming and a second confirming hypothesis will never arrive. Waiting would just
        strand the words.
        """
        tail, self.prev_tail = self.prev_tail, []
        return self._commit(tail)

    @property
    def partial(self) -> List[Word]:
        return list(self.prev_tail)

    def trim_committed(self, before: float) -> None:
        """Forget committed words older than `before` -- they are already displayed and
        we only keep them to build the Whisper prompt."""
        self.committed = [w for w in self.committed if w.end > before]


@dataclass
class AsrConfig:
    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    beam_size: int = 5          # measured affordable: 1.27x beam-1, not the assumed 2x
    min_chunk: float = 1.0      # seconds of new audio before an update
    max_buffer: float = 15.0    # trim target; Whisper truncates past 30s
    hard_buffer: float = 20.0   # escalate the trim ladder past this
    prompt_chars: int = 200


@dataclass
class AsrResult:
    committed: List[Word] = field(default_factory=list)
    partial: List[Word] = field(default_factory=list)
    inference_s: float = 0.0
    skipped_silence: bool = False


class StreamingAsr:
    def __init__(self, cfg: Optional[AsrConfig] = None, vad_gate=None):
        self.cfg = cfg or AsrConfig()
        self.vad_gate = vad_gate  # callable(audio) -> float speech ratio; None = ungated
        log.info("loading %s (%s)", self.cfg.model, self.cfg.compute_type)
        self.model = WhisperModel(
            self.cfg.model, device=self.cfg.device, compute_type=self.cfg.compute_type
        )
        self.hyp = HypothesisBuffer()
        self.buffer = np.empty(0, dtype=np.float32)
        self.buffer_start = 0.0   # absolute stream time of buffer[0]
        self._segment_ends: List[float] = []
        self.dropped_hallucinations = 0

    # -- audio in ----------------------------------------------------------

    def reset(self) -> None:
        """Drop all state. Called when an utterance closes: the next one starts clean,
        and the buffer cannot creep toward Whisper's 30s truncation cliff."""
        self.hyp = HypothesisBuffer()
        self.buffer = np.empty(0, dtype=np.float32)
        self.buffer_start = 0.0
        self._segment_ends = []

    def insert_audio(self, chunk: np.ndarray) -> None:
        self.buffer = np.concatenate([self.buffer, chunk])

    @property
    def buffer_seconds(self) -> float:
        return len(self.buffer) / RATE

    @property
    def ready(self) -> bool:
        return self.buffer_seconds >= self.cfg.min_chunk

    # -- one update --------------------------------------------------------

    def process(self, force_commit: bool = False) -> AsrResult:
        """Run one LocalAgreement update over the current buffer.

        force_commit is the VAD boundary path: the utterance is over, so there is no
        more right-hand context coming and nothing to gain by waiting for a second
        agreeing hypothesis. Commit the tail as-is.
        """
        import time

        if len(self.buffer) == 0:
            return AsrResult(partial=self.hyp.partial)

        # The highest-value anti-hallucination layer: if there is no speech, Whisper is
        # never called, so it cannot invent a subtitler's credit line for the silence.
        if self.vad_gate is not None and self.vad_gate(self.buffer) == 0.0:
            self._trim_silence()
            return AsrResult(partial=self.hyp.partial, skipped_silence=True)

        t0 = time.perf_counter()
        words, seg_ends = self._transcribe()
        dt = time.perf_counter() - t0

        self.hyp.insert(words)
        committed = self.hyp.flush()
        if force_commit:
            committed = committed + self.hyp.force_flush()

        committed = self._drop_hallucinations(committed)
        self._segment_ends = seg_ends
        self._trim()
        return AsrResult(committed=committed, partial=self.hyp.partial, inference_s=dt)

    def _transcribe(self) -> Tuple[List[Word], List[float]]:
        # initial_prompt gives Whisper the recent context so it keeps terminology and
        # casing consistent across updates. This is NOT condition_on_previous_text --
        # that one feeds each segment's own output back into itself within a single call,
        # which is the feedback path that turns one hallucination into an endless loop.
        # Turbo's shallow 4-layer decoder is more loop-prone, not less.
        prompt = "".join(w.text for w in self.hyp.committed)[-self.cfg.prompt_chars :]

        segments, _ = self.model.transcribe(
            self.buffer,
            language="ru",
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
            vad_filter=False,             # our Silero gate runs upstream; this one is an
                                          # offline pre-filter that would shift timestamps
                                          # out from under the bookkeeping above
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,  # repetition-loop detector
        )

        words: List[Word] = []
        seg_ends: List[float] = []
        for seg in segments:
            seg_ends.append(self.buffer_start + seg.end)
            for w in seg.words or []:
                if w.word.strip():
                    words.append(
                        Word(self.buffer_start + w.start, self.buffer_start + w.end, w.word)
                    )
        return words, seg_ends

    def _drop_hallucinations(self, committed: List[Word]) -> List[Word]:
        """Cut artifacts out of the committed words, keeping real speech around them."""
        if not committed:
            return committed
        kept, removed = strip_hallucination_words(committed)
        if not removed:
            return committed

        self.dropped_hallucinations += 1
        cut = [w for w in committed if w not in kept]
        log.warning("cut hallucination: %r", "".join(w.text for w in cut).strip()[:60])
        # Keep hyp.committed consistent: it is the prompt source, and leaving an artifact
        # in it would feed the credit line straight back to the next decode.
        if committed:
            self.hyp.committed = self.hyp.committed[: -len(committed)] + kept
        return kept

    # -- buffer trimming ---------------------------------------------------

    def _trim_silence(self) -> None:
        """Silent buffer: keep a short tail so a word starting right at the edge is not
        cut in half, and drop the rest."""
        keep = int(0.5 * RATE)
        if len(self.buffer) > keep:
            self._cut(len(self.buffer) - keep)

    def _cut(self, samples: int) -> None:
        samples = max(0, min(samples, len(self.buffer)))
        self.buffer = self.buffer[samples:]
        self.buffer_start += samples / RATE
        self.hyp.trim_committed(self.buffer_start - 2.0)

    def _trim(self) -> None:
        """Escalating ladder. The buffer must never reach 30s -- past that Whisper
        silently truncates and words vanish with no error.

        Rung 3 should never fire in practice: the VAD force-commits on every pause and
        meetings pause constantly. If it does fire, that is worth knowing about.
        """
        secs = self.buffer_seconds
        if secs <= self.cfg.max_buffer:
            return

        # 1. preferred: cut at a committed segment boundary
        usable = [e for e in self._segment_ends if e <= self.hyp.last_committed_time]
        if usable:
            self._cut(int((usable[-1] - self.buffer_start) * RATE))
            return

        # 2. no boundary: cut at the last committed word
        if secs > self.cfg.max_buffer and self.hyp.last_committed_time > self.buffer_start:
            self._cut(int((self.hyp.last_committed_time - self.buffer_start) * RATE))
            return

        # 3. nothing committed at all: force it. One possible word error beats losing
        #    every word to a silent truncation at 30s.
        if secs > self.cfg.hard_buffer:
            log.warning(
                "hard buffer trim at %.1fs with nothing committed; forcing", secs
            )
            self._cut(len(self.buffer) - int(10.0 * RATE))
            self.hyp.force_flush()


def words_text(words: List[Word]) -> str:
    return "".join(w.text for w in words)
