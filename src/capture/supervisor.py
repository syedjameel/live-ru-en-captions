"""Platform-independent capture supervisor.

Everything here is about audio *plumbing* rather than any particular audio API, which is
why it sits above the backend: block accumulation, the ring, respawning a dead reader,
noticing the device moved, noticing the source is muted. Each of these exists because it
failed in practice, and each failure looked identical from the outside -- everything
reports success and no audio arrives.

The bugs this file is shaped around, all of them silent:

  * short reads    a raw pipe returns what is available, not what you asked for.
                   Discarding partial reads captured ZERO bytes from a real Bluetooth
                   device while passing every test.
  * device moved   the symbolic default resolves once, at connect time. Unplug a headset
                   and the reader stays glued to a dead device. No error, no exit.
  * suspended      a suspended source starves the reader, and that is NORMAL -- nothing
                   is playing. Respawning cannot help and would clip the first word of
                   whatever comes next.
  * muted          a muted source captures flawlessly and delivers digital silence.
"""

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

from .base import BLOCK_BYTES, BLOCK_SAMPLES, RATE, STALL_TIMEOUT, RingBuffer

log = logging.getLogger(__name__)


class LoopbackCapture:
    """Drives a Reader, emits 512-sample float32 blocks to on_block."""

    def __init__(
        self,
        on_block: Callable[[np.ndarray], None],
        device: Optional[str] = None,
        on_device_change: Optional[Callable[[str], None]] = None,
        on_mute_change: Optional[Callable[[bool], None]] = None,
        backend=None,
        stop_event: Optional[threading.Event] = None,
    ):
        from . import make_backend

        self.devices, self.reader = backend or make_backend()
        self.on_block = on_block
        self.device = device or self.devices.DEFAULT_DEVICE
        self.on_device_change = on_device_change
        # Fires on every mute TRANSITION, not just at startup: checking once means the
        # warning goes stale the moment the user acts on it, and an app still insisting
        # the source is muted after they unmuted it is worse than one that never warned.
        self.on_mute_change = on_mute_change
        self.ring = RingBuffer()

        # Share the app's shutdown flag when given one. With two independent stop events,
        # Ctrl-C reaches parec (it is in our process group) before it reaches capture.stop(),
        # so the watchdog correctly sees a dead reader and revives it -- printing an
        # alarming "audio device changed" on the way out of a perfectly normal quit. It
        # cannot know we are quitting unless it is told, and one signal for the whole app
        # is how it gets told.
        self._stop = stop_event or threading.Event()
        # Serialises spawn against stop. Checking the flag before spawning is not enough:
        # two threads can respawn (watchdog and device watcher) and either can pass the
        # check just as stop() lands, then start a parec nobody will ever read or kill.
        # Observed as a stray process surviving the app.
        self._lock = threading.Lock()
        self._last_byte_at = 0.0
        self._threads: list[threading.Thread] = []
        self._idle_noted = False
        self._muted: Optional[bool] = None
        # Primed so the first watchdog tick checks immediately (~0.5s) rather than waiting
        # out the interval. Lets the watchdog be the single owner of mute reporting --
        # a separate check at startup just reports the same state twice.
        self._mute_tick = 4
        self.respawns = 0

    @property
    def muted(self) -> Optional[bool]:
        return self._muted

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        log.info("capture starting on %s", self.device)
        self._spawn()
        for target in (self._read_loop, self._watchdog_loop, self._device_watch_loop):
            t = threading.Thread(target=target, daemon=True, name=target.__name__)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        # Under the lock: a spawn already in flight completes first and is then torn down
        # here, and any spawn that arrives later sees the flag and declines.
        with self._lock:
            self.reader.stop()
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()

    def _spawn(self) -> bool:
        # Hand the reader the SYMBOLIC name and let the platform resolve it at connect
        # time; resolve() is for QUERIES, where mute and state need a concrete name.
        with self._lock:
            if self._stop.is_set():
                return False
            self.reader.start(self.device)
            self._last_byte_at = time.monotonic()
            return True

    def _respawn(self, why: str) -> None:
        if not self._spawn():
            return  # shutting down
        self.respawns += 1
        log.warning("respawning reader: %s", why)
        if self.on_device_change:
            self.on_device_change(why)

    # -- threads -----------------------------------------------------------

    def _read_loop(self) -> None:
        # Accumulate. read() returns what is available right now, up to n -- it does NOT
        # block until n bytes arrive, and fragments do not align to our block size. Short
        # reads are the norm. (Discarding them looks fine on a device whose fragments
        # happen to be large, and captures nothing at all on one whose are small.)
        buf = bytearray()
        while not self._stop.is_set():
            try:
                data = self.reader.read(BLOCK_BYTES)
            except Exception:
                buf.clear()
                time.sleep(0.05)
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
        """Backstop for what the device watcher cannot see: the reader dying, a pipe
        breaking, a device vanishing."""
        while not self._stop.is_set():
            time.sleep(0.5)
            # Re-check after sleeping. stop() sets the flag AND tears the reader down, so
            # a thread that was already inside the body wakes to find no reader and
            # cheerfully respawns one on the way out -- spawning a parec nobody will ever
            # read. Not a capture failure (audio flowed the whole time), but it is a
            # process leak and it cries wolf in the logs.
            if self._stop.is_set():
                return
            self._check_mute()
            if not self.reader.alive():
                self._respawn("reader exited")
                continue
            if time.monotonic() - self._last_byte_at <= STALL_TIMEOUT:
                continue

            # A SUSPENDED source delivers little or nothing, and that is normal: it just
            # means nothing is playing yet. Respawning cannot help, and one landing
            # exactly as someone starts speaking would clip their first word. Wait.
            state = self.devices.state(self.devices.resolve(self.device))
            if state == "SUSPENDED":
                if not self._idle_noted:
                    log.info("source %s suspended; waiting for audio", self.device)
                    self._idle_noted = True
                self._last_byte_at = time.monotonic()
                continue

            self._idle_noted = False
            self._respawn(f"no audio for {STALL_TIMEOUT}s (state: {state})")
            self._last_byte_at = time.monotonic()

    def _check_mute(self) -> None:
        """Poll for mute transitions in both directions.

        Every ~2s rather than every tick: each check costs a platform query, and nobody
        toggles mute at 2Hz. Reporting the un-mute matters as much as the mute -- a
        warning that never clears is a lie the moment the user fixes what it complained
        about.
        """
        self._mute_tick += 1
        if self._mute_tick < 4:
            return
        self._mute_tick = 0

        m = self.devices.muted(self.devices.resolve(self.device))
        if m is None or m == self._muted:
            return
        first = self._muted is None
        self._muted = m
        if self.on_mute_change and not (first and not m):
            # Stay quiet about the ordinary case of starting out unmuted.
            self.on_mute_change(m)

    def _device_watch_loop(self) -> None:
        try:
            self.devices.watch_default(lambda why: self._respawn(why), self._stop)
        except Exception:
            log.exception("device watcher died; the watchdog still covers stalls")
