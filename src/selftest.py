"""Verify this machine can actually run the translator, and how fast.

Replaces the ad-hoc bench/ scripts with one command that matters at install time. Two of
those checks are not optional if you care about output quality:

  * the RTF gate -- the whole design assumes inference is faster than realtime, and that
    depends on the GPU in front of you, not the one it was developed on.
  * the prefix-bias check -- above ~0.2 the translator silently DROPS content while
    staying perfectly fluent, which is the worst failure this system has and is invisible
    in any test that only looks at whether the English reads well.
"""

import sys
import time

import numpy as np

from .render import Renderer


def _hz(n):
    return f"{n/1e9:.1f}GB" if n > 1e9 else f"{n/1e6:.0f}MB"


def run(model: str = "large-v3-turbo", beam: int = 5) -> int:
    r = Renderer()
    fails, warns = [], []

    def ok(label, detail=""):
        r.info(f"  \033[32mok\033[0m   {label}{'  ' + detail if detail else ''}")

    def bad(label, detail=""):
        r.info(f"  \033[31mFAIL\033[0m {label}{'  ' + detail if detail else ''}")
        fails.append(label)

    def warn(label, detail=""):
        r.info(f"  \033[33mwarn\033[0m {label}{'  ' + detail if detail else ''}")
        warns.append(label)

    print("\nself-test\n")

    # 1. audio ---------------------------------------------------------------
    import shutil
    import subprocess

    if not shutil.which("parec") or not shutil.which("pactl"):
        bad("pulseaudio tools", "parec/pactl missing - install pulseaudio-utils")
    else:
        from .capture import default_sink, resolve_device, source_state

        sink = default_sink()
        if not sink:
            bad("default sink", "pactl get-default-sink returned nothing")
        else:
            dev = resolve_device("@DEFAULT_MONITOR@")
            ok("default sink", sink)
            state = source_state(dev)
            if state is None:
                warn("monitor source", f"{dev} not listed - captions may not start")
            else:
                ok("monitor source", f"{dev} ({state})")

            # actually pull bytes; the format conversion is server-side and must work
            try:
                p = subprocess.run(
                    ["parec", "--device=@DEFAULT_MONITOR@", "--format=s16le",
                     "--rate=16000", "--channels=1", "--raw"],
                    capture_output=True, timeout=2,
                )
                n = len(p.stdout)
            except subprocess.TimeoutExpired as e:
                n = len(e.stdout or b"")
            if n == 0:
                warn("loopback capture", "no bytes in 2s (normal if the sink is suspended)")
            else:
                ok("loopback capture", f"{n} bytes in 2s ({n/32000:.1f}s of 16k mono)")

    # 2. gpu -----------------------------------------------------------------
    from . import cuda_libs

    cuda_libs.preload()  # a no-op if importing asr/translate already did it
    import ctranslate2

    n_cuda = ctranslate2.get_cuda_device_count()
    if n_cuda == 0:
        warn("cuda", "no GPU - will run on CPU and almost certainly too slow")
        device, compute = "cpu", "int8"
    else:
        ok("cuda", f"{n_cuda} device(s), {cuda_libs.loaded_count} pip CUDA libs preloaded")
        device, compute = "cuda", "int8_float16"

    # 3. vad -----------------------------------------------------------------
    try:
        from .vad import RATE, SileroOnnx, speech_ratio

        vm = SileroOnnx()
        silence = speech_ratio(np.zeros(RATE * 3, dtype=np.float32), vm)
        rng = np.random.default_rng(0)
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(RATE * 3) / RATE)).astype(np.float32)
        if silence != 0.0:
            # This is the gate that stops Whisper inventing a subtitler's sign-off for
            # silence. If it ever fires on silence, captions will hallucinate.
            bad("vad silence gate", f"silence scored {silence:.3f}, must be 0.000")
        else:
            ok("vad silence gate", "silence -> 0.000 (whisper never sees it)")
        _ = speech_ratio(tone, vm)
    except Exception as e:
        bad("vad", str(e)[:60])

    # 4. mt ------------------------------------------------------------------
    try:
        from .translate import PREFIX_BIAS_BETA, OpusMtTranslator

        mt = OpusMtTranslator(device=device, compute_type=compute)
        t0 = time.perf_counter()
        out = mt.translate("Добрый день, коллеги. Давайте начнём совещание.")
        dt = (time.perf_counter() - t0) * 1000
        if "meeting" not in out.lower() and "colleagues" not in out.lower():
            bad("translation", f"unexpected output: {out!r}")
        else:
            ok("translation", f"{dt:.0f}ms - {out!r}")

        # The content-retention check. Fluency is not the thing to test: at too high a
        # bias the model emits perfect English that silently omits what was said.
        stale = mt.translate("Мы вчера в Москве")
        full = mt.translate("Мы вчера в Москве были на конференции.", prefix=stale)
        if "conference" not in full.lower():
            bad("prefix bias", f"beta={PREFIX_BIAS_BETA} DROPS CONTENT: {full!r}")
        else:
            ok("prefix bias", f"beta={PREFIX_BIAS_BETA} keeps late content")
    except Exception as e:
        bad("mt", str(e)[:80])

    # 5. asr + the RTF gate --------------------------------------------------
    try:
        from faster_whisper import WhisperModel

        r.info(f"  ..   loading {model} ({compute}) - first run downloads ~1.6GB")
        t0 = time.perf_counter()
        m = WhisperModel(model, device=device, compute_type=compute)
        load_s = time.perf_counter() - t0

        def timed(audio, bs):
            # transcribe() returns (generator, info). Listing the TUPLE consumes nothing
            # and measures nothing -- it reported 0.01s for a 15s buffer. The generator
            # is where the work happens, so it must be drained.
            t0 = time.perf_counter()
            segs, _ = m.transcribe(audio, language="ru", beam_size=bs,
                                   condition_on_previous_text=False)
            list(segs)
            return time.perf_counter() - t0

        rng = np.random.default_rng(0)
        probe = (0.05 * rng.standard_normal(16000 * 15)).astype(np.float32)
        timed(probe[:16000], 1)  # warm up
        med = sorted(timed(probe, beam) for _ in range(3))[1]
        ok("whisper", f"loaded in {load_s:.1f}s")

        # Noise has nothing to decode, so this measures the ENCODER -- which is the
        # constant, dominant cost (Whisper zero-pads every buffer to a 30s mel window).
        # Real speech adds decode on top; measured ~1.5x on Russian. Budget accordingly
        # rather than reporting a number that flatters the machine.
        est = med * 1.5
        budget = 1.0  # one LocalAgreement update per min_chunk=1.0s
        detail = f"encoder {med:.2f}s -> ~{est:.2f}s with speech, vs {budget:.1f}s budget"
        if est > budget:
            bad("RTF gate", f"{detail} - TOO SLOW. Try --beam 1, --min-chunk 2.0, "
                            f"or --model small")
        elif est > budget * 0.8:
            warn("RTF gate", f"{detail} - tight; consider --beam 1")
        else:
            ok("RTF gate", f"{detail} ({budget/est:.1f}x headroom)")
    except Exception as e:
        bad("whisper", str(e)[:80])

    print()
    if fails:
        r.notice(f"{len(fails)} check(s) FAILED: {', '.join(fails)}")
        return 1
    if warns:
        r.notice(f"{len(warns)} warning(s): {', '.join(warns)}")
    r.info("\033[32mready\033[0m - run:  ru-en-captions\n")
    return 0


if __name__ == "__main__":
    sys.exit(run())
