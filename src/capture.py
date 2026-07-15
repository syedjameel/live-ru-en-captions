"""System loopback audio capture via PulseAudio.

parec reads the default sink's monitor and does the format conversion server-side, so
we get exactly the 16kHz s16le mono Whisper wants regardless of what the sink actually
runs at (measured: a 44.1kHz/24-bit/stereo Bluetooth A2DP monitor converts transparently).

The awkward part is @DEFAULT_MONITOR@. It resolves once, at connect time. Change the
output device mid-meeting -- unplug a Bluetooth headset, say -- and the default sink
moves while parec stays attached to the old, now-silent monitor. It does not error and
it does not exit; bytes just stop. Captions die and nothing says why. Hence the
supervisor: two independent detectors, because each one alone has a blind spot.
"""

import logging
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

log = logging.getLogger(__name__)

RATE = 16000
BLOCK_SAMPLES = 512           # Silero v5 at 16kHz requires exactly this. Not negotiable.
BLOCK_BYTES = BLOCK_SAMPLES * 2
RING_SECONDS = 30
STALL_TIMEOUT = 3.0           # no bytes for this long => respawn


def default_sink() -> Optional[str]:
    try:
        out = subprocess.run(
            ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2
        )
        return out.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


@dataclass
class Source:
    """A PulseAudio capture source.

    is_monitor separates the two things you can point this at, and they behave very
    differently. A monitor taps what the machine is PLAYING: clean, digital, exactly what
    the meeting app emitted. A real input is a MICROPHONE: room echo, AGC, and everything
    else audible in the room. Both work; the monitor is materially more accurate.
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


def list_sources() -> List[Source]:
    """Every capture source, with names a human recognises.

    Parsed from `pactl list sources`, not `short`: only the long form carries Description
    and `Monitor of Sink:`, and the latter is `n/a` for a real microphone. That is the
    reliable way to tell a mic from a monitor -- matching ".monitor" in the source name is
    a guess about naming conventions that happens to hold here.
    """
    try:
        p = subprocess.run(
            ["pactl", "list", "sources"], capture_output=True, text=True, timeout=3
        )
    except (subprocess.SubprocessError, OSError):
        return []

    out: List[Source] = []
    name = desc = mon = None

    def flush():
        if name:
            out.append(Source(name, desc or name, mon not in (None, "n/a")))

    for raw in p.stdout.splitlines():
        line = raw.strip()
        if line.startswith("Source #"):
            flush()
            name = desc = mon = None
        elif line.startswith("Name:"):
            name = line[len("Name:") :].strip()
        elif line.startswith("Description:"):
            desc = line[len("Description:") :].strip()
        elif line.startswith("Monitor of Sink:"):
            mon = line[len("Monitor of Sink:") :].strip()
    flush()
    return out


def resolve_device(device: str) -> Optional[str]:
    """Turn @DEFAULT_MONITOR@ into the concrete source name it currently points at."""
    if device != "@DEFAULT_MONITOR@":
        return device
    sink = default_sink()
    return f"{sink}.monitor" if sink else None


def source_muted(name: Optional[str]) -> Optional[bool]:
    """Is this source muted? None if unknown.

    Worth checking before blaming the pipeline: a muted mic captures perfectly and
    delivers digital silence. The app reports "listening", bytes flow at the full rate,
    nothing errors -- and no caption ever appears. Exactly the kind of failure that looks
    like a bug in everything except the one thing that is actually wrong.
    """
    if not name:
        return None
    try:
        out = subprocess.run(["pactl", "get-source-mute", name],
                             capture_output=True, text=True, timeout=2)
    except (subprocess.SubprocessError, OSError):
        return None
    txt = out.stdout.strip().lower()
    if "yes" in txt:
        return True
    if "no" in txt:
        return False
    return None


def source_state(name: Optional[str]) -> Optional[str]:
    """RUNNING / IDLE / SUSPENDED, or None if unknown."""
    if not name:
        return None
    try:
        out = subprocess.run(
            ["pactl", "list", "sources", "short"], capture_output=True, text=True, timeout=2
        )
    except (subprocess.SubprocessError, OSError):
        return None
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 5 and parts[1] == name:
            return parts[-1].strip()
    return None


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


class LoopbackCapture:
    """parec supervisor. Emits 512-sample float32 blocks to on_block."""

    def __init__(
        self,
        on_block: Callable[[np.ndarray], None],
        device: str = "@DEFAULT_MONITOR@",
        on_device_change: Optional[Callable[[str], None]] = None,
        on_mute_change: Optional[Callable[[bool], None]] = None,
    ):
        self.on_block = on_block
        self.device = device
        self.on_device_change = on_device_change
        # Fires on every mute TRANSITION, not just at startup. Checking once and never
        # again means the warning goes stale the moment the user acts on it -- the app
        # keeps insisting the source is muted after they unmuted it, which is worse than
        # not warning at all.
        self.on_mute_change = on_mute_change
        self.ring = RingBuffer()

        self._proc: Optional[subprocess.Popen] = None
        self._stop = threading.Event()
        self._last_byte_at = 0.0
        self._sink = None
        self._threads: list[threading.Thread] = []
        self._idle_noted = False
        self._muted: Optional[bool] = None
        # Primed so the first watchdog tick checks immediately (~0.5s) instead of waiting
        # out the 2s interval. Lets the watchdog be the single owner of mute reporting --
        # a separate check at startup just double-reports the same state.
        self._mute_tick = 4
        self.respawns = 0

    @property
    def muted(self) -> Optional[bool]:
        return self._muted

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self._sink = default_sink()
        log.info("capture starting on %s (sink=%s)", self.device, self._sink)
        self._spawn()
        for target in (self._read_loop, self._watchdog_loop, self._sink_watch_loop):
            t = threading.Thread(target=target, daemon=True, name=target.__name__)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()

    # -- parec process -----------------------------------------------------

    def _spawn(self) -> None:
        self._kill()
        cmd = [
            "parec",
            f"--device={self.device}",
            "--format=s16le",
            f"--rate={RATE}",
            "--channels=1",
            "--raw",
            "--latency-msec=50",  # else the server picks a power-saving (high) latency
        ]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
        )
        self._last_byte_at = time.monotonic()

    def _kill(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def _respawn(self, why: str) -> None:
        self.respawns += 1
        log.warning("respawning parec: %s", why)
        self._spawn()
        if self.on_device_change:
            self.on_device_change(why)

    def _check_mute(self) -> None:
        """Poll for mute transitions in both directions.

        Every ~2s rather than every watchdog tick: each check is a pactl subprocess, and
        nobody toggles mute often enough to need 2Hz. Reporting the un-mute matters as
        much as reporting the mute -- a warning that never clears is a lie the moment the
        user fixes the thing it complained about.
        """
        self._mute_tick += 1
        if self._mute_tick < 4:
            return
        self._mute_tick = 0

        m = source_muted(resolve_device(self.device))
        if m is None or m == self._muted:
            return
        first = self._muted is None
        self._muted = m
        if self.on_mute_change and not (first and not m):
            # Stay quiet about the ordinary case of starting out unmuted.
            self.on_mute_change(m)

    # -- threads -----------------------------------------------------------

    def _read_loop(self) -> None:
        # parec's stdout is a raw pipe: read(n) returns whatever is available right now,
        # up to n -- it does NOT block until n bytes arrive. PulseAudio's fragments do not
        # align to our 1024-byte block, so short reads are the norm, not an error.
        # Accumulate and emit whole blocks. (Discarding short reads instead looks fine on
        # a device whose fragments happen to be large, and captures literally nothing on
        # one whose fragments are small.)
        buf = bytearray()
        while not self._stop.is_set():
            proc = self._proc
            if not proc or not proc.stdout:
                time.sleep(0.05)
                continue
            try:
                data = proc.stdout.read(BLOCK_BYTES)
            except (ValueError, OSError):
                buf.clear()  # pipe closed under us by a respawn
                continue
            if not data:
                time.sleep(0.005)
                continue

            self._last_byte_at = time.monotonic()
            buf += data
            while len(buf) >= BLOCK_BYTES:
                chunk = bytes(buf[:BLOCK_BYTES])
                del buf[:BLOCK_BYTES]
                block = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                self.ring.push(block)
                self.on_block(block)

    def _watchdog_loop(self) -> None:
        """Backstop for what the sink watcher cannot see: parec dying, the pipe breaking,
        a device vanishing."""
        while not self._stop.is_set():
            time.sleep(0.5)
            self._check_mute()
            if self._proc and self._proc.poll() is not None:
                self._respawn("parec exited")
                continue
            if time.monotonic() - self._last_byte_at <= STALL_TIMEOUT:
                continue

            # A SUSPENDED source delivers little or nothing, and that is normal: it just
            # means nothing is playing yet. Respawning cannot help, and a respawn landing
            # exactly when someone starts speaking would clip their first word. Wait
            # instead. (During a real call the sink stays RUNNING because the meeting app
            # holds the stream open, so this mainly covers the time before it starts.)
            state = source_state(resolve_device(self.device))
            if state == "SUSPENDED":
                if not self._idle_noted:
                    log.info("source %s suspended; waiting for audio", self.device)
                    self._idle_noted = True
                self._last_byte_at = time.monotonic()
                continue

            self._idle_noted = False
            self._respawn(f"no audio for {STALL_TIMEOUT}s (source state: {state})")
            self._last_byte_at = time.monotonic()

    def _sink_watch_loop(self) -> None:
        """Primary detector: react to a default-sink change immediately rather than
        waiting out the watchdog's 3s of dead air."""
        try:
            proc = subprocess.Popen(
                ["pactl", "subscribe"], stdout=subprocess.PIPE, text=True, bufsize=1
            )
        except OSError:
            log.warning("pactl subscribe unavailable; relying on watchdog alone")
            return
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                if "on server" not in line:
                    continue
                new = default_sink()
                if new and new != self._sink:
                    old, self._sink = self._sink, new
                    self._respawn(f"default sink {old} -> {new}")
        finally:
            proc.terminate()
