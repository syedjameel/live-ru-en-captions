"""Platform-independent capture contract.

Everything above this line (VAD, ASR, MT) assumes one thing about audio: it arrives as
**16kHz mono float32, in blocks of exactly 512 samples**. That is not a convention, it is
load-bearing -- Silero rejects any other frame size, and Whisper's mel front-end expects
16kHz.

On Linux that contract is nearly free: PulseAudio resamples server-side, so a 44.1kHz
24-bit stereo Bluetooth monitor arrives already converted. That is a gift from parec, NOT
a property of audio, and encoding it as an assumption is exactly how a port breaks. WASAPI
hands you the device's native format and leaves the conversion to you.

So: a Reader owns getting to 16kHz mono s16. Whatever it takes on that platform.
"""

import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol

import numpy as np

RATE = 16000
BLOCK_SAMPLES = 512           # Silero at 16kHz requires exactly this. Not negotiable.
BLOCK_BYTES = BLOCK_SAMPLES * 2
RING_SECONDS = 30
STALL_TIMEOUT = 3.0           # no bytes for this long => something is wrong


@dataclass
class Source:
    """A capture source.

    is_monitor separates the two things you can point this at, and they behave very
    differently. A monitor taps what the machine is PLAYING: clean, digital, exactly what
    the app emitted. A real input is a MICROPHONE: room echo, AGC, and everything else
    audible. Both work; the monitor is materially more accurate.
    """

    name: str
    description: str
    is_monitor: bool

    @property
    def label(self) -> str:
        d = self.description
        if self.is_monitor and d.lower().startswith("monitor of "):
            d = d[len("monitor of ") :]
        return f"{'System audio' if self.is_monitor else 'Microphone'} · {d}"


class Devices(Protocol):
    """Enumerating and inspecting sources. One implementation per platform."""

    DEFAULT_DEVICE: str

    def list_sources(self) -> List[Source]:
        ...

    def resolve(self, device: str) -> Optional[str]:
        """Turn a symbolic name (the platform's 'default') into a concrete source."""
        ...

    def default_output(self) -> Optional[str]:
        """Human-readable name of the current default output, for status lines."""
        ...

    def muted(self, name: Optional[str]) -> Optional[bool]:
        """None if unknown.

        Worth asking: a muted source captures flawlessly and delivers digital silence.
        Bytes flow at the full rate, nothing errors, and no caption ever appears.
        """
        ...

    def state(self, name: Optional[str]) -> Optional[str]:
        """RUNNING / IDLE / SUSPENDED / None. A suspended source starves the reader, and
        that is normal rather than a fault -- it just means nothing is playing yet."""
        ...

    def watch_default(self, on_change: Callable[[str], None], stop: threading.Event) -> None:
        """Block until `stop`, calling on_change when the default output moves.

        Platforms differ wildly here (pactl subscribe vs IMMNotificationClient vs plain
        polling), which is exactly why it lives behind the interface. A backend with no
        event source may simply poll, or return immediately and lean on the watchdog.
        """
        ...


class Reader(Protocol):
    """Pulls audio from one device.

    **Contract: read() returns 16kHz mono signed-16 little-endian bytes.** Getting there
    is the implementation's problem -- resample, downmix, whatever the platform needs.

    read() may return fewer bytes than asked, or none at all; the supervisor accumulates.
    Short reads are normal, not an error: discarding them looks fine on a device whose
    fragments happen to be large and captures literally nothing on one whose are small.
    """

    def start(self, device: str) -> None:
        ...

    def read(self, n: int) -> bytes:
        ...

    def stop(self) -> None:
        ...

    def alive(self) -> bool:
        """False if the reader died and needs respawning."""
        ...


class RingBuffer:
    """Fixed-duration float32 audio ring. Overwrites oldest on overflow.

    Overflow means something downstream is badly stuck; we drop old audio rather than
    grow without bound, and say so, because silent unbounded growth is worse.
    """

    def __init__(self, seconds: int = RING_SECONDS, rate: int = RATE):
        self._buf = deque(maxlen=(seconds * rate) // BLOCK_SAMPLES)
        self._lock = threading.Lock()
        self.dropped_blocks = 0

    def push(self, block: np.ndarray) -> None:
        with self._lock:
            if len(self._buf) == self._buf.maxlen:
                self.dropped_blocks += 1
            self._buf.append(block)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._buf:
                return np.empty(0, dtype=np.float32)
            return np.concatenate(list(self._buf))

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf) * BLOCK_SAMPLES
