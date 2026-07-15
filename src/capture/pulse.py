"""PulseAudio / PipeWire backend (Linux).

parec does the format conversion server-side, so the Reader contract (16kHz mono s16)
costs us nothing here: point it at a 44.1kHz 24-bit stereo Bluetooth monitor and it hands
back exactly what Whisper wants. Do not mistake that for how audio works -- it is a gift
from PulseAudio, and WASAPI will send the bill.

The awkward part is @DEFAULT_MONITOR@. It resolves once, at connect time. Change the
output device mid-call -- unplug a Bluetooth headset, say -- and the default sink moves
while parec stays attached to the old, now-silent monitor. It does not error and it does
not exit; bytes just stop. Captions die and nothing says why. Hence watch_default().
"""

import logging
import subprocess
import threading
from typing import Callable, List, Optional

from .base import Source

log = logging.getLogger(__name__)


class PulseDevices:
    DEFAULT_DEVICE = "@DEFAULT_MONITOR@"

    def list_sources(self) -> List[Source]:
        """Parsed from `pactl list sources`, not `short`: only the long form carries
        Description (a name a human recognises) and `Monitor of Sink:`, which is `n/a`
        for a real microphone. That is the reliable mic-vs-monitor test -- matching
        ".monitor" in the source name is a guess about naming conventions.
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

    def default_output(self) -> Optional[str]:
        try:
            out = subprocess.run(
                ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2
            )
            return out.stdout.strip() or None
        except (subprocess.SubprocessError, OSError):
            return None

    def resolve(self, device: str) -> Optional[str]:
        if device != self.DEFAULT_DEVICE:
            return device
        sink = self.default_output()
        return f"{sink}.monitor" if sink else None

    def muted(self, name: Optional[str]) -> Optional[bool]:
        if not name:
            return None
        try:
            out = subprocess.run(
                ["pactl", "get-source-mute", name], capture_output=True, text=True, timeout=2
            )
        except (subprocess.SubprocessError, OSError):
            return None
        txt = out.stdout.strip().lower()
        if "yes" in txt:
            return True
        if "no" in txt:
            return False
        return None

    def state(self, name: Optional[str]) -> Optional[str]:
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

    def watch_default(self, on_change: Callable[[str], None], stop: threading.Event) -> None:
        """React to a default-sink change immediately, rather than waiting out the
        watchdog's 3s of dead air."""
        try:
            proc = subprocess.Popen(
                ["pactl", "subscribe"], stdout=subprocess.PIPE, text=True, bufsize=1
            )
        except OSError:
            log.warning("pactl subscribe unavailable; relying on the watchdog alone")
            return
        current = self.default_output()
        try:
            for line in proc.stdout:
                if stop.is_set():
                    break
                if "on server" not in line:
                    continue
                new = self.default_output()
                if new and new != current:
                    old, current = current, new
                    on_change(f"default sink {old} -> {new}")
        finally:
            proc.terminate()


class ParecReader:
    """parec on stdout.

    --latency-msec=50 because the server otherwise picks a power-saving (high) latency.
    50ms is noise against a ~1.4s caption.
    """

    def __init__(self, rate: int, block_bytes: int):
        self.rate = rate
        self.block_bytes = block_bytes
        self._proc: Optional[subprocess.Popen] = None

    def start(self, device: str) -> None:
        self.stop()
        self._proc = subprocess.Popen(
            [
                "parec",
                f"--device={device}",
                "--format=s16le",
                f"--rate={self.rate}",
                "--channels=1",
                "--raw",
                "--latency-msec=50",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def read(self, n: int) -> bytes:
        p = self._proc
        if not p or not p.stdout:
            return b""
        try:
            return p.stdout.read(n) or b""
        except (ValueError, OSError):
            return b""  # pipe closed under us by a respawn

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def alive(self) -> bool:
        return bool(self._proc and self._proc.poll() is None)
