"""WASAPI loopback backend (Windows). NOT IMPLEMENTED.

This file is a contract and a set of warnings, not a stub to be filled in casually.

Why it is empty rather than written-but-untested: every real bug in this stack has had
the same shape -- everything reports success and no audio arrives. A raw pipe read that
discarded short reads captured ZERO bytes from a real Bluetooth device while passing 18
tests, a wav pipeline, and a null-sink live test. Silero returned 0.001 for all input
until cross-checked against Whisper. A muted mic captured flawlessly at the full byte
rate. Not one of those was findable by reading the code. A WASAPI backend written without
a Windows machine to run it on would ship that same class of bug, undetectable from the
author's side, and "Windows: supported" would be a lie.

So it raises. When someone has a Windows box with an NVIDIA GPU, this is what to write.

WHAT IS ALREADY VERIFIED
  Every dependency has win_amd64 wheels: ctranslate2, onnxruntime, PyAudioWPatch
  ("PortAudio fork with WASAPI loopback support"), soxr, nvidia-cublas-cu12,
  nvidia-cudnn-cu12. The ML core (asr, pipeline, translate, vad, overlay) has no platform
  dependencies. Tk is bundled with python.org builds, and -topmost behaves better on
  Windows than on X11.

WHAT IS ACTUALLY HARD

1. RESAMPLING IS BACK, AND IT IS YOURS.
   The Reader contract is 16kHz mono s16 (see base.py). On Linux parec delivers that free
   because PulseAudio converts server-side. WASAPI hands you the endpoint's native mix
   format -- typically 48kHz stereo float32 -- and converts nothing. So this Reader must
   downmix to mono and resample 48k -> 16k itself. 48/16 is an exact 3:1 decimation, but
   you still need an anti-alias filter first or you will fold 8-16kHz content back into
   the speech band and quietly degrade every caption. Use soxr; do not hand-roll it.
   Do NOT assume 48k -- read the endpoint's actual mix format at open time. A device
   running at 44.1k needs 147:160 resampling, which is exactly why soxr exists.

2. LOOPBACK IS A FLAG ON AN *OUTPUT* DEVICE.
   PyAudioWPatch opens loopback by pointing at the output endpoint's companion loopback
   device, not at an input. Its `get_loopback_device_info_generator()` finds them.
   Listing "sources" therefore means output endpoints (is_monitor=True) plus real inputs
   (is_monitor=False) -- the same Source shape, found a completely different way.

3. THERE IS NO `pactl subscribe`.
   Devices.watch_default must either poll the default endpoint (cheap, ~1s, and honest)
   or implement IMMNotificationClient via comtypes. Poll first. The same failure applies
   as on Linux: a device change that goes unnoticed means captions stop dead with no
   error.

4. MUTE NEEDS pycaw.
   Devices.muted has no pactl equivalent; it is IAudioEndpointVolume.GetMute() through
   pycaw. This matters more than it sounds -- see the docstring in base.Devices.muted.
   Returning None (unknown) is acceptable and safe; the supervisor just stays quiet.

5. A LOOPBACK ENDPOINT WITH NOTHING PLAYING MAY YIELD NOTHING, OR SILENCE.
   Which of the two decides whether the watchdog's stall detection fires constantly.
   Check `Devices.state` semantics against reality before trusting the SUSPENDED path.

6. cuda_libs.preload() IS POSIX-SHAPED.
   It globs `nvidia/*/lib/*.so*` and calls CDLL. On Windows the wheels put DLLs in
   `nvidia/*/bin/`, and Python 3.8+ needs os.add_dll_directory() rather than plain CDLL.
   That function needs a Windows branch before CTranslate2 will load.

HOW TO KNOW IT WORKS -- run these, do not reason about them:
  * `ru-en-captions --selftest` passes, including the RTF gate on that GPU.
  * Play a Russian YouTube video: captions appear. (This is the test that has found more
    real bugs here than every unit test combined.)
  * Byte rate is exactly 32000 B/s sustained. Anything less means dropped audio.
  * Change the default output device mid-run: captions resume, and say so.
  * Mute the source: the warning appears. Unmute: it clears.
  * 60s of silence produces zero captions -- not a hallucinated subtitle credit.
"""

from .base import Reader, Source  # noqa: F401

_MSG = (
    "Windows capture is not implemented yet.\n"
    "       The port is one file -- src/capture/wasapi.py -- and it documents exactly\n"
    "       what to write and how to verify it. It is deliberately unwritten rather\n"
    "       than written-and-untested: audio fails by reporting success and producing\n"
    "       nothing, so a backend nobody has run is not support.\n"
    "       Linux (PulseAudio/PipeWire) works today."
)


class WasapiDevices:
    DEFAULT_DEVICE = "@DEFAULT_LOOPBACK@"

    def __init__(self):
        raise NotImplementedError(_MSG)


class WasapiReader:
    def __init__(self, rate: int, block_bytes: int):
        raise NotImplementedError(_MSG)
