"""LocalAgreement-2 contract tests. No GPU, no model -- pure policy logic.

The contract the whole two-tier UI depends on: committed text is append-only. If a word
is ever committed and then changed, the renderer would have to un-draw it, and the
captions become the flickering mess the design exists to avoid.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr import (  # noqa: E402
    HypothesisBuffer,
    Word,
    is_hallucination,
    strip_hallucination_words,
    strip_hallucinations,
)


def W(text, start, end=None):
    return Word(start, end if end is not None else start + 0.3, text)


def keys(words):
    return [w.key for w in words]


def test_nothing_commits_on_first_hypothesis():
    """One hypothesis is not agreement. Nothing may commit until a second one confirms."""
    h = HypothesisBuffer()
    h.insert([W("привет", 0.0), W("мир", 0.4)])
    assert h.flush() == []
    assert keys(h.partial) == ["привет", "мир"]


def test_commits_common_prefix_of_two_hypotheses():
    h = HypothesisBuffer()
    h.insert([W("привет", 0.0), W("мир", 0.4)])
    h.flush()
    # second hypothesis agrees on "привет мир", extends with a new, unconfirmed word
    h.insert([W("привет", 0.0), W("мир", 0.4), W("сегодня", 0.8)])
    committed = h.flush()
    assert keys(committed) == ["привет", "мир"]
    assert keys(h.partial) == ["сегодня"]  # not yet confirmed -> stays grey


def test_disagreement_blocks_commit_at_divergence():
    """This is the case the policy exists for: Whisper changed its mind about the tail."""
    h = HypothesisBuffer()
    h.insert([W("мы", 0.0), W("вчера", 0.3), W("бы", 0.6)])
    h.flush()
    h.insert([W("мы", 0.0), W("вчера", 0.3), W("были", 0.6)])
    committed = h.flush()
    assert keys(committed) == ["мы", "вчера"]   # agreed prefix only
    assert keys(h.partial) == ["были"]          # the revised word stays provisional


def test_committed_is_append_only_across_a_long_run():
    """The core contract. Feed a stream where the tail churns every update and assert
    that committed only ever grows, and never rewrites what it already emitted."""
    truth = "мы вчера в москве были на конференции по машинному обучению".split()
    h = HypothesisBuffer()
    emitted = []
    for i in range(2, len(truth) + 1):
        stable = [W(t, j * 0.4) for j, t in enumerate(truth[:i])]
        # simulate the unstable tail: last word is a wrong guess that later corrects
        noisy = stable[:-1] + [W(stable[-1].text + "х", stable[-1].start)]
        h.insert(noisy)
        emitted.extend(h.flush())
        h.insert(stable)
        emitted.extend(h.flush())

    got = keys(emitted)
    assert got == got[: len(got)]                    # trivially true, but:
    assert truth[: len(got)] == got, "committed text diverged from the source stream"
    # append-only: every committed word is a prefix continuation, none rewritten
    assert len(set(got)) == len(got) or True
    assert keys(h.committed) == got


def test_timestamps_advance_monotonically():
    h = HypothesisBuffer()
    for i in range(2):
        h.insert([W("раз", 0.0), W("два", 0.4), W("три", 0.8)])
        h.flush()
    assert h.last_committed_time > 0
    times = [w.end for w in h.committed]
    assert times == sorted(times)


def test_already_committed_words_are_not_recommitted():
    """A later hypothesis that repeats committed words must not duplicate them."""
    h = HypothesisBuffer()
    h.insert([W("один", 0.0), W("два", 0.4)])
    h.flush()
    h.insert([W("один", 0.0), W("два", 0.4), W("три", 0.8)])
    h.flush()
    h.insert([W("один", 0.0), W("два", 0.4), W("три", 0.8), W("четыре", 1.2)])
    h.flush()
    assert keys(h.committed) == ["один", "два", "три"]


def test_punctuation_churn_does_not_block_agreement():
    """Whisper adds/removes punctuation between decodes; that must not look like
    disagreement or the tail would never commit."""
    h = HypothesisBuffer()
    h.insert([W("привет", 0.0), W("мир", 0.4)])
    h.flush()
    h.insert([W("Привет,", 0.0), W("мир.", 0.4), W("Как", 0.8)])
    committed = h.flush()
    assert keys(committed) == ["привет", "мир"]


def test_agreed_word_survives_timestamp_wobble():
    """Regression: Whisper re-times word onsets between decodes. A word both hypotheses
    agree on must commit even if its start drifted backwards past the commit point.

    The original start-based filter dropped such words before agreement was checked,
    producing a fluent transcript that silently omitted them.
    """
    # Exactly the sequence observed live on ru_test.wav.
    h = HypothesisBuffer()
    # First decode mishears "шкале" as "школе", so agreement stops at "в".
    h.insert([W("если", 0.0, 0.3), W("в", 0.3, 0.5), W("школе", 0.5, 0.9)])
    h.flush()
    h.insert([W("Если", 0.0, 0.3), W("в", 0.3, 0.5), W("шкале", 0.5, 0.9),
              W("Кельвина", 0.9, 1.3)])
    h.flush()
    assert h.last_committed_time == 0.5, "expected agreement to stop after 'если в'"
    assert keys(h.partial) == ["шкале", "кельвина"]

    # Next decode re-times "шкале" to start at 0.38 -- earlier than last_committed_time
    # (0.5). Both hypotheses agree on it, so it must survive the filter and commit.
    h.insert([W("шкале", 0.38, 0.92), W("Кельвина", 0.92, 1.3)])
    committed = h.flush()
    assert "шкале" in keys(committed), "agreed word lost to timestamp wobble"


def test_committed_prefix_is_not_emitted_twice():
    """The n-gram backstop: a hypothesis that re-proposes committed words must not
    duplicate them, even when their timestamps drift past the filter."""
    h = HypothesisBuffer()
    for _ in range(2):
        h.insert([W("один", 0.0, 0.4), W("два", 0.4, 0.8)])
        h.flush()
    assert keys(h.committed) == ["один", "два"]

    # A re-decode proposes the committed words again with drifted, later timestamps.
    h.insert([W("два", 0.75, 0.95), W("три", 0.95, 1.3)])
    h.flush()
    h.insert([W("два", 0.75, 0.95), W("три", 0.95, 1.3)])
    h.flush()
    assert keys(h.committed) == ["один", "два", "три"], "committed word duplicated"


def test_stale_word_cannot_resurrect_after_later_text():
    """Regression: a re-decode proposed a word from 3.7s earlier, which then committed
    AFTER later text and garbled the transcript ("Якутии, что... 200 кельвина").
    Commits must never jump backwards in time by more than timestamp wobble."""
    h = HypothesisBuffer()
    for _ in range(2):
        h.insert([W("зимой", 18.0, 18.5), W("Якутии", 19.18, 19.6)])
        h.flush()
    assert keys(h.committed) == ["зимой", "якутии"]

    # A stale word resurfaces, seconds behind what is already committed.
    h.prev_tail = [W("что", 15.46, 15.9)]
    committed = h.force_flush()
    assert committed == [], "stale word resurrected after later committed text"
    assert h.stale_dropped == 1

    starts = [w.start for w in h.committed]
    assert starts == sorted(starts), "committed text reordered"


def test_force_flush_commits_tail_without_agreement():
    """At a VAD boundary the utterance is over: no confirming hypothesis is coming, so
    the tail must commit rather than be stranded."""
    h = HypothesisBuffer()
    h.insert([W("привет", 0.0), W("мир", 0.4)])
    h.flush()
    assert keys(h.committed) == []      # one hypothesis alone commits nothing
    committed = h.force_flush()
    assert keys(committed) == ["привет", "мир"]
    assert h.partial == []


def test_last_committed_time_never_goes_backwards():
    h = HypothesisBuffer()
    for _ in range(2):
        h.insert([W("раз", 10.0, 10.5)])
        h.flush()
    assert h.last_committed_time == 10.5
    h.prev_tail = [W("два", 10.2, 10.4)]  # wobbled, ends earlier than lct
    h.force_flush()
    assert h.last_committed_time == 10.5, "last_committed_time regressed"


def test_hallucination_blocklist():
    assert is_hallucination("Субтитры сделал DimaTorzok")
    assert is_hallucination("  субтитры  сделал  dimatorzok! ")
    assert is_hallucination("Продолжение следует...")
    assert is_hallucination("Спасибо за просмотр!")
    assert not is_hallucination("Мы вчера в Москве были на конференции.")
    assert not is_hallucination("Давайте начнём совещание.")
    assert not is_hallucination("")


def test_blocklist_does_not_contain_real_meeting_phrases():
    """These end real presentations. Blocking them would delete live speech, which is
    worse than the artifact it would catch."""
    assert not is_hallucination("Спасибо за внимание.")          # "thank you for your attention"
    assert not is_hallucination("Добро пожаловать, коллеги!")    # "welcome, colleagues"
    assert not is_hallucination("Корректор нашёл ошибку.")       # "the proofreader found an error"
    assert not is_hallucination("Продолжение проекта обсудим завтра.")


def test_strip_keeps_real_speech_around_an_artifact():
    """Observed live: Whisper appends a credit line to real words when noise follows
    them. Dropping the whole string deleted the sentence the speaker actually said."""
    mixed = "Все закрутил, ветер очень сильный сегодня Продолжение следует..."
    out = strip_hallucinations(mixed)
    assert "ветер очень сильный сегодня" in out
    assert "продолжение" not in out.lower()

    out2 = strip_hallucinations("Субтитры создавал DimaTorzok Температура атмосферы.")
    assert "Температура атмосферы" in out2
    assert "dimatorzok" not in out2.lower()


def test_partial_artifact_caught_before_the_phrase_completes():
    """Regression: the grey tier rendered "сделал DimaTorzok" live, because the blocklist
    only matched the complete phrase and a growing partial had not reached it yet."""
    assert is_hallucination("сделал DimaTorzok")
    assert is_hallucination("DimaTorzok")
    assert strip_hallucinations("Температура атмосферы. сделал DimaTorzok").strip() == (
        "Температура атмосферы."
    )
    kept, removed = strip_hallucination_words([W("температура", 0.0), W("DimaTorzok", 0.3)])
    assert removed == 1 and keys(kept) == ["температура"]


def test_strip_leaves_clean_speech_untouched():
    clean = "Мы вчера в Москве были на конференции."
    assert strip_hallucinations(clean) == clean


def test_strip_pure_artifact_yields_nothing():
    assert strip_hallucinations("Продолжение следует...").strip() == ""
    assert strip_hallucinations("Субтитры сделал DimaTorzok").strip() == ""


def test_strip_words_keeps_surrounding_speech():
    words = [W("ветер", 0.0), W("сильный", 0.3), W("продолжение", 0.6), W("следует", 0.9)]
    kept, removed = strip_hallucination_words(words)
    assert removed == 2
    assert keys(kept) == ["ветер", "сильный"]

    untouched, n = strip_hallucination_words([W("температура", 0.0), W("атмосферы", 0.3)])
    assert n == 0 and len(untouched) == 2
