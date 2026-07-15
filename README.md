# live-ru-en-captions

Local, real-time Russian→English captions for **whatever is playing on your machine** — a
Telemost call, a YouTube video, a recording. It reads system loopback audio, so nothing in
the pipeline knows or cares which app produced the sound: no microphone, no cloud, no
per-minute cost, and no audio leaves the machine.

RU→EN only, and the name says so deliberately: `language="ru"` is fixed and the translation
model is East-Slavic→English. It will not quietly do something else.

## Install

```bash
./install.sh
```

One command. Checks prerequisites, creates a venv, installs pinned deps, fetches ~1.9GB of
models, builds the translation model, and self-tests the machine. Idempotent — re-running
skips whatever is already done.

Then either launch **RU→EN Captions** from your apps menu, or:

```bash
.venv/bin/ru-en-captions --gui      # control window
.venv/bin/ru-en-captions --overlay  # terminal + caption bar, no window
```

### Requirements

- **Linux with PulseAudio or PipeWire** (`parec`, `pactl`). See [Platforms](#platforms).
- **Python 3.10+**
- **NVIDIA GPU, ~2.5GB free VRAM.** It runs on CPU but far too slowly for live use.

`install.sh` verifies all of this up front and tells you the fix rather than dying halfway
through a 2GB download.

## Use

```bash
ru-en-captions --gui           # control window: settings, start/stop, live captions
ru-en-captions                 # captures the default sink's monitor
ru-en-captions --overlay       # + big always-on-top caption bar
ru-en-captions --selftest      # check this machine, and how fast
ru-en-captions --list-devices  # show PulseAudio sources
ru-en-captions --show-source   # also print the Russian
```

### Control window (`--gui`)

`install.sh` adds **RU→EN Captions** to your apps menu, so it runs with no terminal at all.
The window has the audio source, model, overlay font size, Start/Stop, a status line, and a
scrolling transcript that shows **both tiers**, like the terminal and the overlay: committed
English in white, and the provisional partial in grey italic at the bottom, rewritten in
place until it firms up into white.

The CLI is not going anywhere — it is still the right interface for `--selftest`,
`--show-source` and debugging. The window is additive.

Two things worth knowing, because both are easy to get wrong:

- **Start returns in ~50ms.** The ~4s model load (a minute on first run) happens on a
  worker thread; doing it inline would freeze the window mid-click and look like a crash.
- **The overlay is a Toplevel child of the window, not a second `tk.Tk()`.** A process gets
  exactly one Tk root, and a second one fails in confusing ways.

Useful knobs if `--selftest` says you are tight on speed: `--beam 1`, `--min-chunk 2.0`,
`--model small`.

### On-screen overlay

`--overlay` adds a borderless subtitle bar that floats above every other window, so you can
read captions while looking at the meeting. The terminal keeps printing either way.

```bash
ru-en-captions --overlay --overlay-font-size 34
ru-en-captions --overlay --overlay-position top --overlay-opacity 0.95
```

- **Never takes focus** — the window is unmanaged, so typing still goes to the meeting.
- **Drag it** anywhere with the mouse.
- **X11 only in practice.** Wayland does not let an ordinary client force itself above
  other windows, by design. On this box (`XDG_SESSION_TYPE=x11`) it works. If the overlay
  cannot start it warns and falls back to terminal-only rather than taking the app down.
- It does **not** pass clicks through: it will swallow mouse clicks in its own area. Drag
  it out of the way if that matters. (Click-through needs XShape input regions; not done.)

## What to expect

- **grey text ≈ 1s** — provisional; it reshuffles as the sentence's meaning resolves
- **white text ≈ 1.4s** — permanent, never rewritten

Millisecond latency is not achievable and the audio port is not why. Whisper cannot
transcribe a word until it has heard past it, and Russian→English cannot be translated
until the clause lands (Russian tolerates verb-final order, marks roles by case so
constituents reorder freely, and has no articles). Human simultaneous interpreters lag
2–4s for the same reason. The loopback's real benefit is signal quality — no room echo,
no mic AGC, no speaker bleed — which buys accuracy, not speed.

## Measured (RTX 3060 Laptop, 60s of real Russian speech)

| | |
|---|---|
| RTF | 0.39 (2.5× faster than realtime) |
| commit latency | median 1.4s, p90 2.1s |
| retention vs offline Whisper | 94.7% |
| VRAM | ~1.2GB model, ~2.2GB peak |
| hallucinations on silence | 0 |

Note offline Whisper is the *comparison ceiling, not truth* — it has its own error rate
(it renders Больцмана as "Больсмана"). 94.7% is agreement with it, not accuracy.

## Models

Everything runs locally. Nothing is sent anywhere. ~1.9GB on disk, ~2.2GB VRAM.

| Role | Model | Runtime | Size | License |
|---|---|---|---|---|
| **Speech → text** | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (via [`mobiuslabsgmbh/faster-whisper-large-v3-turbo`](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo)) | faster-whisper / CTranslate2, `int8_float16`, beam 5 | 809M params, ~1.6GB disk, ~1.2GB VRAM | MIT |
| **RU → EN** | [`Helsinki-NLP/opus-mt-tc-big-zle-en`](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-zle-en) | CTranslate2, `int8_float16`, beam 2 | ~230M params, 235MB | **CC-BY-4.0** |
| **Voice activity** | [`silero-vad`](https://github.com/snakers4/silero-vad) (`silero_vad.onnx`) | onnxruntime, CPU | 2.3MB | MIT |

### Why these, and not the obvious alternatives

**`large-v3-turbo`, not `distil-large-v3`.** Distil-Whisper is the tempting pick — smaller
and faster — and it is **English-only**. On Russian it would produce confident nonsense.
Turbo keeps large-v3's encoder *unchanged* (the part doing the acoustic work) and prunes
the decoder from 32 layers to 4. Russian is not among the languages OpenAI flags as
degraded in turbo (Thai and Cantonese are).

**`opus-mt-tc-big-zle-en`, not `opus-mt-ru-en`.** The obvious name scores **31.4 BLEU** on
newstest2019 ru→en; this one scores **41.6**. It is easy to miss because
`opus-mt-tc-big-ru-en` does not exist — the big model is only reachable through the
East-Slavic (`zle`) language group. Ten BLEU for the same latency.

**Silero, not webrtcvad.** webrtcvad is a 2011 energy detector that fires on keyboard
clicks and fan noise — exactly the material that makes Whisper hallucinate. Silero is a
trained net, 2MB, <1ms/frame, and correctly scores drill noise, engine noise, wind and
silence all at 0.000.

**Not `task="translate"`.** Whisper can translate to English in one pass, which would
delete the MT stage entirely — but turbo's fine-tune *excluded* translation data, so it
performs poorly at it. Only full `large-v3` can, and it would be one-way and unswappable.

## Architecture

```
  PulseAudio                  ┌──────────── PipelineThread (GPU) ────────────┐
  default sink                │                                              │
       │ monitor              │   Silero VAD ──► StreamingAsr ──► TwoTier    │
       ▼                      │   (CPU, 0.1ms)   (Whisper)        MT         │
  parec ──► CaptureThread ──► │        │              │            │         │
  16k s16   ring buffer  audio│        │              ▼            ▼         │
  mono      + watchdog     _q │        │         grey partial   white commit │
            + sink watch      └────────┼──────────────┼────────────┼─────────┘
                                       │              ▼            ▼
                              sentence boundary   Renderer (terminal) + Overlay (Tk)
```

**Capture** (`capture.py`) — `parec` on `@DEFAULT_MONITOR@`. PulseAudio resamples
server-side, so a 44.1kHz/24-bit/stereo Bluetooth monitor arrives as 16kHz s16 mono for
free. A supervisor watches for the default sink changing (unplug a headset mid-call and
`@DEFAULT_MONITOR@` would otherwise stay glued to a dead device, silently).

**VAD** (`vad.py`) — Silero on 512-sample frames. Two jobs: gate the ASR so Whisper never
sees non-speech, and mark sentence boundaries. Meetings are 40–60% silence, so every pause
is a free resync point that resets accumulated latency to zero.

**ASR** (`asr.py`) — faster-whisper + **LocalAgreement-2**: re-transcribe the buffer each
update and commit the longest common prefix of the two most recent hypotheses. A word that
survives being re-decoded *with more right-hand context* will not change again, so one
confirmation is enough to lock it in.

**Translation** (`translate.py`) — the commit policy runs on the MT **input**, not its
output. Because the Russian handed to it is already immutable and sentence-shaped, the
English is stable *by construction* — the model never has to un-say anything.

**Pipeline** (`pipeline.py`) — the two tiers come from **different ASR passes**:

- **grey** = the running LocalAgreement hypothesis, translated. Fast (~1s), provisional,
  and it reshuffles because Russian meaning genuinely is not determined until the clause
  lands. Grey saying so is honest.
- **white** = the *completed utterance re-transcribed in one clean pass*, translated.

That second pass is the single biggest quality win here: **86.7% → 94.7%** retention. It is
free because the caption only ever flushes at a sentence boundary anyway — and at that
instant the utterance is finished, so we have all the context offline Whisper would have
had for that sentence. Reading a finished sentence once beats stitching together fragments
that were each decoded blind to what followed.

**Threading** (`main.py`) — threads, not multiprocessing or asyncio. CTranslate2 and
onnxruntime both release the GIL for every computation, so Python only holds the lock to
move arrays between queues. Backpressure rule: *drop stale work, never drop obligations* —
a stale partial is worthless the moment a newer one exists, but dropped audio is words gone
forever.

## Notes for whoever touches this next

Most sharp edges are documented at their call sites. The ones that cost real time:

- **Hallucination is a NON-SPEECH problem, not a silence problem.** Measured on
  large-v3-turbo: drill-like, engine-like and wind-like noise all produce a subtitle
  credit line, same as silence. In every case Whisper reports `no_speech_prob=0.000` and
  `avg_logprob≈-0.2` — maximally confident about text it invented from nothing. So
  `no_speech_threshold` / `log_prob_threshold` **do not catch this**; don't tune them for
  it. Silero scores all of them 0.000 and is correct, so the VAD gate handles the pure
  cases — but speech *near* a drill legitimately opens the gate and Whisper appends a
  credit line to the real words. Hence: **strip the artifact, never drop the string.**
- **Blocklist entries must be phrases no one would say in a meeting.** "Спасибо за
  внимание" ("thank you for your attention") ends half of all presentations; blocking it
  deletes real speech, which is worse than the artifact it catches.
- **Silero needs 576 samples, not 512** — 512 new + a 64-sample context from the previous
  frame. Feed it a bare 512 and it returns ~0.001 for everything, silently, forever.
- **parec's stdout is a raw pipe.** `read(n)` returns what is available, not n. Short reads
  are normal; discarding them captures nothing on devices with small fragments.
- **`transcribe()` returns `(generator, info)`.** `list(...)` on the tuple consumes nothing
  and measures nothing. Drain the generator.
- **Opus-MT encode must append `</s>`** or the decoder degenerates into a repetition loop
  that looks exactly like a bad model.
- **Decode with `target.spm`, not `source.spm`** (the latter is the Russian vocab).
- **`prefix_bias_beta` must stay ≤0.2.** At ≥0.3 it silently *drops content* while staying
  fluent — the worst failure this system has. `--selftest` guards this. Test content
  retention, not fluency.
- **Never filter ASR words by start time** — Whisper re-times onsets between decodes, so
  words vanish before agreement is checked. Filter on end.
- **No system CUDA libs here** — `src/cuda_libs.py` preloads the pip wheels; setting
  `LD_LIBRARY_PATH` from Python does not work (glibc reads it once, at process start).
- **`uv venv`**, not `python -m venv` — `python3-venv` is absent and needs sudo.

## Development

```bash
uv pip install -e ".[dev]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -q
```

13 tests, pure logic, no GPU needed. They cover the LocalAgreement contract — committed
text is append-only and never rewritten — plus the two regressions that caused silent word
loss. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is needed if ROS is on your `PYTHONPATH`.

Anything needing a GPU lives in `--selftest` instead.

## Platforms

| | |
|---|---|
| **Linux** (PulseAudio / PipeWire) | **Supported.** This is what it is developed and tested on. |
| **Windows** (WASAPI loopback) | **EXPERIMENTAL — never been run.** Written blind; see below. |
| **macOS** | No. CoreAudio has no loopback; it needs a virtual device such as BlackHole. |

Capture lives behind one contract, so adding a platform means writing one file:

```
LoopbackCapture (supervisor.py)   platform-independent: blocks, ring, respawn,
        |                         device-moved, muted
        +-- Devices  }  base.py protocols
        +-- Reader   }
                |
                +-- pulse.py    PulseAudio / PipeWire  (Linux)    works
                +-- wasapi.py   WASAPI loopback        (Windows)  experimental
```

### Windows

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

**This has never been run on a Windows machine.** It is written against verified APIs and
plausible, not working-until-proven. Expect to debug — `src/capture/wasapi.py` ends with a
checklist and a ranked list of what is most likely wrong.

What is verified: every dependency has a `win_amd64` wheel, the backend satisfies the same
protocols as the Linux one, and the resampler arithmetic is measured (48k→16k converges to
0.333324 with a fixed ~20ms filter buffer, no drift over 10 minutes). What is not verified
is everything that only hardware can answer.

If captions never appear, start with `--selftest`: `loopback capture` should report
63000–64000 bytes in 2s. Roughly half means the resample ratio is wrong; zero means the
endpoint never opened.

Everything above capture — VAD, ASR, MT, overlay, GUI — is already platform-independent,
and every Windows dependency has a `win_amd64` wheel (ctranslate2, onnxruntime,
PyAudioWPatch, soxr, nvidia-cublas/cudnn). So the port is real work, not a rewrite.

**Why `wasapi.py` is empty rather than written-but-untested:** every real bug in this
stack has had the same shape — everything reports success and no audio arrives. A raw pipe
read that discarded short reads captured *zero bytes* from a real Bluetooth device while
passing 19 tests, a wav pipeline, and a null-sink live test. Silero returned 0.001 for all
input until cross-checked against Whisper. A muted mic captured flawlessly at the full byte
rate. None of those were findable by reading code. A backend nobody has run is not support,
so the file documents the contract, the traps (resampling is yours again — PulseAudio's
server-side conversion is a gift, not a property of audio), and how to verify it.

## Licenses and attribution

This project is MIT (see `LICENSE`). The models it downloads are not all MIT — worth
knowing before you ship anything built on it:

| Component | License | Obligation |
|---|---|---|
| `opus-mt-tc-big-zle-en` | **CC-BY-4.0** | **Attribution required.** Credit Helsinki-NLP / the OPUS-MT project if you redistribute it or its output. Commercial use is allowed. |
| Whisper (OpenAI) | MIT | none beyond the notice |
| Silero VAD | MIT | none beyond the notice |
| faster-whisper, CTranslate2, onnxruntime | MIT | none beyond the notice |

Nothing is vendored — `install.sh` fetches each model from its upstream at install time,
so this repo ships no model weights.

Built on: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) ·
[CTranslate2](https://github.com/OpenNMT/CTranslate2) ·
[Silero VAD](https://github.com/snakers4/silero-vad) ·
[OPUS-MT / Helsinki-NLP](https://github.com/Helsinki-NLP/Opus-MT) ·
[OpenAI Whisper](https://github.com/openai/whisper). The commit policy is
LocalAgreement-2, from [Macháček et al., *Turning Whisper into Real-Time Transcription
System*](https://arxiv.org/abs/2307.14743) (implemented here rather than vendored).

## Status

Phase 1 (terminal app) works end-to-end live. Phase 2 (Chrome MV3 extension overlaying
captions on a meeting tab) is designed but not built.

Not yet verified: a real Telemost call, and the Bluetooth hot-swap path — the supervisor is
written and its watchdog is exercised, but an actual mid-call device switch is untested.
