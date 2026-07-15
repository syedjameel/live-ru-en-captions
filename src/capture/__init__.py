"""Audio capture: one contract, one backend per platform.

    LoopbackCapture (supervisor.py)   platform-independent: blocks, ring, respawn,
                                      device-moved, muted
            |
            +-- Devices  }  base.py protocols
            +-- Reader   }
                    |
                    +-- pulse.py    PulseAudio / PipeWire   (Linux)     implemented
                    +-- wasapi.py   WASAPI loopback         (Windows)   not yet

The seam is here rather than in `if sys.platform` branches scattered through the code, so
adding a platform means writing one file against a stated contract.

Windows is not supported yet, deliberately rather than accidentally: a capture backend
that cannot be run cannot be trusted. Every real bug in this stack has been of the form
"reports success, produces nothing" -- short reads, suspended sources, muted mics -- and
every one was caught by running it on hardware, never by reading it. See wasapi.py.
"""

import sys
from typing import List, Optional, Tuple

from .base import (  # noqa: F401
    BLOCK_BYTES,
    BLOCK_SAMPLES,
    RATE,
    RING_SECONDS,
    STALL_TIMEOUT,
    Devices,
    Reader,
    RingBuffer,
    Source,
)
from .supervisor import LoopbackCapture  # noqa: F401


class UnsupportedPlatform(RuntimeError):
    pass


def make_backend() -> Tuple[Devices, Reader]:
    """Pick the backend for this OS. Raises rather than guessing."""
    if sys.platform.startswith("linux"):
        from .pulse import ParecReader, PulseDevices

        return PulseDevices(), ParecReader(RATE, BLOCK_BYTES)

    if sys.platform == "win32":
        try:
            from .wasapi import WasapiDevices, WasapiReader
        except ImportError as e:
            raise UnsupportedPlatform(
                f"Windows capture needs extra packages: {e}\n"
                "       uv pip install -r requirements-windows.txt"
            ) from e
        return WasapiDevices(), WasapiReader(RATE, BLOCK_BYTES)

    raise UnsupportedPlatform(
        f"no capture backend for {sys.platform!r}.\n"
        "       Linux (PulseAudio/PipeWire) is supported; Windows (WASAPI) is in progress.\n"
        "       macOS would need a loopback device such as BlackHole."
    )


_devices: Optional[Devices] = None


def devices() -> Devices:
    """The active platform's device interface, created once."""
    global _devices
    if _devices is None:
        _devices, _ = make_backend()
    return _devices


# Module-level helpers. These keep the call sites in gui/main/selftest free of platform
# details -- they ask "is this source muted?", not "what does pactl say?".

def list_sources() -> List[Source]:
    return devices().list_sources()


def default_sink() -> Optional[str]:
    return devices().default_output()


def resolve_device(device: str) -> Optional[str]:
    return devices().resolve(device)


def source_muted(name: Optional[str]) -> Optional[bool]:
    return devices().muted(name)


def source_state(name: Optional[str]) -> Optional[str]:
    return devices().state(name)


def default_device() -> str:
    """The symbolic 'whatever this machine is playing' source for this platform."""
    return devices().DEFAULT_DEVICE
