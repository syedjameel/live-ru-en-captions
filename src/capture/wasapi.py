"""WASAPI loopback backend (Windows). EXPERIMENTAL -- has never been run.

Written without a Windows machine to test on. It is plausible, not verified. Every real
bug in this stack has been of the form "everything reports success and no audio arrives"
-- a pipe read that discarded short reads captured ZERO bytes from a real Bluetooth device
while passing 19 tests, a wav pipeline, and a null-sink live test; Silero returned 0.001
for all input until cross-checked against Whisper; a muted mic captured flawlessly at the
full byte rate. None were findable by reading code. Assume this file has bugs of that
shape, and use the checklist at the bottom before believing it.

WHAT IS DIFFERENT FROM LINUX, AND WHY IT MATTERS

  Resampling is ours now. On Linux parec delivers 16kHz mono because PulseAudio converts
  server-side -- a gift from parec, not a property of audio. WASAPI shared mode hands over
  the endpoint's native mix format (usually 48kHz stereo) and converts nothing. So this
  Reader downmixes and resamples to meet the contract in base.py, using a STATEFUL soxr
  stream: resampling each chunk independently leaves a filter discontinuity at every
  boundary -- never loud enough to notice, plenty loud enough to cost accuracy.

  Loopback is a property of an OUTPUT endpoint, not an input. You do not open "the
  monitor"; you find the loopback companion of the speakers and open that as an input.

  There is no `pactl subscribe`. watch_default polls. Honest, cheap, and a second of lag
  on a device change is invisible against a 1.4s caption.
"""

import logging
import threading
from typing import Callable, List, Optional

import numpy as np

from .base import Source

log = logging.getLogger(__name__)

# Imported eagerly so a missing dependency names itself rather than surfacing later as a
# mysterious absence of audio. __init__.make_backend turns this into a clear message.
try:
    import pyaudiowpatch as pyaudio
except ImportError as e:  # pragma: no cover - windows only
    raise ImportError(
        "PyAudioWPatch is required for Windows capture (pip install PyAudioWPatch)"
    ) from e

try:
    import soxr
except ImportError as e:  # pragma: no cover - windows only
    raise ImportError("soxr is required for Windows capture (pip install soxr)") from e


class WasapiDevices:
    DEFAULT_DEVICE = "@DEFAULT_LOOPBACK@"

    def __init__(self):
        self._pa = pyaudio.PyAudio()

    def __del__(self):
        try:
            self._pa.terminate()
        except Exception:
            pass

    # -- enumeration -------------------------------------------------------

    def _wasapi_info(self):
        return self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)

    def _default_speakers(self) -> Optional[dict]:
        try:
            return self._pa.get_device_info_by_index(
                self._wasapi_info()["defaultOutputDevice"]
            )
        except (OSError, KeyError):
            return None

    def loopback_for(self, speakers: dict) -> Optional[dict]:
        """The loopback companion of an output endpoint.

        Loopback devices are separate entries shadowing each output, and name matching is
        the only stable link PortAudio exposes between the two. Fragile if two endpoints
        share a name prefix -- see the checklist.
        """
        if speakers.get("isLoopbackDevice"):
            return speakers
        try:
            for lb in self._pa.get_loopback_device_info_generator():
                if speakers["name"] in lb["name"]:
                    return lb
        except (OSError, StopIteration):
            pass
        return None

    def list_sources(self) -> List[Source]:
        out: List[Source] = []
        seen = set()
        try:
            for lb in self._pa.get_loopback_device_info_generator():
                if lb["name"] not in seen:
                    seen.add(lb["name"])
                    out.append(Source(lb["name"], lb["name"], True))
        except (OSError, StopIteration):
            pass

        # Real inputs, WASAPI host API only -- otherwise the same microphone appears again
        # through MME and DirectSound.
        try:
            api = self._wasapi_info()["index"]
            for i in range(self._pa.get_device_count()):
                d = self._pa.get_device_info_by_index(i)
                if d.get("hostApi") != api:
                    continue
                if d.get("maxInputChannels", 0) <= 0 or d.get("isLoopbackDevice"):
                    continue
                if d["name"] not in seen:
                    seen.add(d["name"])
                    out.append(Source(d["name"], d["name"], False))
        except (OSError, KeyError):
            pass
        return out

    def resolve(self, device: str) -> Optional[str]:
        if device != self.DEFAULT_DEVICE:
            return device
        spk = self._default_speakers()
        if not spk:
            return None
        lb = self.loopback_for(spk)
        return lb["name"] if lb else None

    def default_output(self) -> Optional[str]:
        spk = self._default_speakers()
        return spk["name"] if spk else None

    # -- state -------------------------------------------------------------

    def muted(self, name: Optional[str]) -> Optional[bool]:
        """Mute state via pycaw, or None if we cannot tell.

        None is the safe answer -- the supervisor simply stays quiet. Wrong is not safe:
        claiming muted when it is not sends the user chasing a phantom.

        Only the default render endpoint is checked. A muted output silences its loopback,
        which is the case that matters; per-device and per-microphone mute would need the
        endpoint enumerated by name and is not done here.
        """
        if not name:
            return None
        try:
            from ctypes import POINTER, cast

            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            spk = AudioUtilities.GetSpeakers()
            iface = spk.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            vol = cast(iface, POINTER(IAudioEndpointVolume))
            return bool(vol.GetMute())
        except Exception:
            return None  # pycaw absent or COM unhappy: unknown, not muted

    def state(self, name: Optional[str]) -> Optional[str]:
        """WASAPI exposes no RUNNING/IDLE/SUSPENDED notion to report.

        None matters here: the supervisor treats SUSPENDED as "normal, wait" and anything
        else as "stalled, respawn". A quiet Windows endpoint should still deliver silence
        rather than starve the reader, so the stall path should not fire -- but if it
        respawns constantly in practice, this is the first thing to look at.
        """
        return None

    def watch_default(self, on_change: Callable[[str], None], stop: threading.Event) -> None:
        """Poll for the default output moving; there is no pactl subscribe here.

        IMMNotificationClient via comtypes would be event-driven and 'proper'. Polling is a
        tenth of the code and one second of lag is invisible next to a 1.4s caption.
        """
        current = self.default_output()
        while not stop.wait(1.0):
            new = self.default_output()
            if new and new != current:
                old, current = current, new
                on_change(f"default output {old} -> {new}")


class WasapiReader:
    """Reads a WASAPI loopback (or input) endpoint, meeting the 16kHz mono s16 contract.

    Non-blocking by design: read() returns whatever is available, which is what the
    supervisor expects. A blocking read would hang the read loop whenever an endpoint went
    quiet, and the watchdog would respawn a reader that was merely waiting.
    """

    QUALITY = "HQ"  # soxr: VHQ/HQ/MQ/LQ. HQ is inaudible here and cheap.

    def __init__(self, rate: int, block_bytes: int):
        self.rate = rate
        self.block_bytes = block_bytes
        self._pa = pyaudio.PyAudio()
        self._devices = WasapiDevices()
        self._stream = None
        self._rs = None
        self._channels = 1
        self._native_rate = 48000
        self._buf = bytearray()
        self._dead = False

    def _find(self, device: str) -> Optional[dict]:
        if device == WasapiDevices.DEFAULT_DEVICE:
            spk = self._devices._default_speakers()
            return self._devices.loopback_for(spk) if spk else None
        for i in range(self._pa.get_device_count()):
            try:
                d = self._pa.get_device_info_by_index(i)
            except OSError:
                continue
            if d["name"] == device and d.get("maxInputChannels", 0) > 0:
                return d
        return None

    def start(self, device: str) -> None:
        self.stop()
        info = self._find(device)
        if not info:
            log.error("no WASAPI capture endpoint matches %r", device)
            self._dead = True
            return

        # The endpoint's native rate and channel count are not negotiable in shared mode:
        # ask for its own or the open fails. paInt16 IS negotiable -- PortAudio converts
        # from the device's float32, which is the one conversion we get free here.
        self._channels = max(1, int(info.get("maxInputChannels", 2)))
        self._native_rate = int(info.get("defaultSampleRate", 48000))
        try:
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=self._channels,
                rate=self._native_rate,
                input=True,
                input_device_index=int(info["index"]),
                frames_per_buffer=int(self._native_rate * 0.05),  # ~50ms, as on Linux
            )
        except OSError:
            log.exception("could not open %r", device)
            self._stream = None
            self._dead = True
            return

        self._rs = (
            soxr.ResampleStream(
                self._native_rate, self.rate, 1, dtype="float32", quality=self.QUALITY
            )
            if self._native_rate != self.rate
            else None
        )
        self._buf.clear()
        self._dead = False
        log.info(
            "WASAPI open: %s @ %dHz x%d -> %dHz mono",
            info["name"], self._native_rate, self._channels, self.rate,
        )

    def _convert(self, raw: bytes) -> bytes:
        x = np.frombuffer(raw, dtype=np.int16)
        if self._channels > 1:
            # A trailing partial frame would break the reshape; drop it rather than crash.
            n = (len(x) // self._channels) * self._channels
            x = x[:n].reshape(-1, self._channels).mean(axis=1)
        f = x.astype(np.float32) / 32768.0
        if self._rs is not None:
            f = self._rs.resample_chunk(f)
        if f.size == 0:
            return b""
        return (np.clip(f, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

    def read(self, n: int) -> bytes:
        if not self._stream:
            return b""
        try:
            avail = self._stream.get_read_available()
            if avail > 0:
                raw = self._stream.read(avail, exception_on_overflow=False)
                self._buf += self._convert(raw)
        except OSError:
            # Endpoint vanished mid-read (unplugged, format changed). Report death so the
            # supervisor respawns instead of spinning on a corpse.
            log.warning("WASAPI read failed; marking reader dead")
            self._dead = True
            return b""
        if not self._buf:
            return b""
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def stop(self) -> None:
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except OSError:
                pass
        self._stream = None
        self._rs = None
        self._buf.clear()

    def alive(self) -> bool:
        return bool(self._stream) and not self._dead


# HOW TO VERIFY -- run these on the target machine. Do not reason about them; this file was
# written blind, and reasoning is precisely what missed every bug that mattered here.
#
#   1. ru-en-captions --list-devices
#        Loopback endpoints under "System audio", microphones under "Microphones". Empty
#        or identical lists mean list_sources/_find is wrong.
#   2. ru-en-captions --selftest
#        "loopback capture" should report 63000-64000 bytes in 2s. 32000 B/s is
#        arithmetic, not a target -- but expect to be ~500-1000 bytes short, because soxr
#        holds ~20-30ms internally as filter state. (Measured on the resampler itself:
#        that deficit PLATEAUS at ~250-500 samples over 10 minutes of audio and the ratio
#        converges to 0.333324, so it is a fixed buffer, not drift. A deficit that GROWS
#        with time would mean a wrong ratio and an hour-long meeting slipping behind.)
#        Roughly half means the ratio is wrong; zero means the endpoint never opened.
#   3. Play a Russian YouTube video. Captions appear.
#        This single test has found more real bugs here than every unit test combined.
#   4. Then stop the video for 60s.
#        Silence must produce NO captions -- not a hallucinated subtitle credit. Credits
#        mean the VAD gate is not seeing the audio it thinks it is.
#   5. Change the default output device while running (headphones in/out).
#        Captions resume within a few seconds and the UI says the device changed.
#   6. Mute the speakers.
#        The warning appears; unmuting clears it. If it never fires, pycaw is missing --
#        acceptable, but know that rather than wonder.
#
# Most likely to be wrong, in order:
#   * the resample ratio -- check the byte rate in step 2 before looking at anything else
#   * loopback name matching in loopback_for() when endpoints share a name prefix
#   * whether a quiet endpoint delivers silence or nothing, which decides whether the
#     stall path in supervisor.py fires constantly (see WasapiDevices.state)
