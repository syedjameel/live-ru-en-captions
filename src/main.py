"""Live RU->EN captions from system audio.

    parec ──► CaptureThread ──► audio_q ──► PipelineThread ──► Renderer
              (LoopbackCapture's           (VAD + ASR + MT,
               own reader/watchdog          all GIL-releasing C++)
               /sink-watch threads)

Threads, not multiprocessing and not asyncio. CTranslate2 releases the GIL for every
computation method, and so does onnxruntime, so Python only holds the lock to shuttle
arrays between queues -- microseconds against a ~300ms inference. Multiprocessing would
duplicate the CUDA context on a card that is also driving the display, and asyncio is the
wrong shape for work that is GPU-bound rather than IO-bound.

Backpressure rule: drop stale work, never drop obligations.
  - parec -> audio_q      never drop. Dropped audio is words gone forever.
  - audio_q -> pipeline   never drop; RTF is ~0.4 so it keeps up, and every pause fully
                          resyncs. If it ever does fall behind, say so loudly rather
                          than silently lag.
  - partial captions      free to drop -- a stale hypothesis is worthless the instant a
                          newer one exists. Pipeline debounces internally.

Usage:
    python -m src.main                 # live, from the default sink's monitor
    python -m src.main --device NAME   # a specific PulseAudio source
    python -m src.main --list-devices
"""

import argparse
import logging
import queue
import signal
import sys
import threading
import time
from typing import Optional

import numpy as np

from .asr import AsrConfig
from .capture import LoopbackCapture, RATE, default_sink, resolve_device
from .pipeline import Pipeline
from .render import Renderer
from .vad import FRAME_SAMPLES

log = logging.getLogger("translator")

# ~30s of 32ms frames. A cap rather than a limit: if we ever reach it something is very
# wrong, and an unbounded queue would just trade captions for a memory leak.
AUDIO_QUEUE_MAX = 1000


class App:
    def __init__(self, cfg: AsrConfig, device: str, show_source: bool, overlay=None,
                 on_status=None, on_caption=None, on_partial=None):
        self.render = Renderer(show_source=show_source)
        self.overlay = overlay  # optional on-screen bar; terminal output is unaffected
        # Optional sinks for a GUI. All are called from worker threads, so anything
        # touching a toolkit must marshal to its own thread.
        self.on_status = on_status
        self.on_caption = on_caption    # committed: permanent, append-only
        self.on_partial = on_partial    # provisional: replaces itself, may reshuffle
        self.audio_q: queue.Queue = queue.Queue(maxsize=AUDIO_QUEUE_MAX)
        self.stop = threading.Event()
        self.device = device
        self.cfg = cfg

        self.pipeline: Optional[Pipeline] = None
        self.capture: Optional[LoopbackCapture] = None
        self._worker: Optional[threading.Thread] = None

        self.frames_in = 0
        self.frames_dropped = 0
        self.started_at = 0.0
        self._lagging = False
        self._sink_label: Optional[str] = None

    # -- audio in ----------------------------------------------------------

    def _on_block(self, block: np.ndarray) -> None:
        """Called from the capture thread. Must never block: parec is realtime and a
        stall here backs up into the kernel pipe."""
        self.frames_in += 1
        try:
            self.audio_q.put_nowait(block)
        except queue.Full:
            self.frames_dropped += 1
            if self.frames_dropped in (1, 100, 1000):
                log.error(
                    "audio queue full (%d frames dropped) - pipeline cannot keep up",
                    self.frames_dropped,
                )

    def _on_mute_change(self, muted: bool) -> None:
        """Called on every transition, so the warning clears when the user acts on it."""
        dev = resolve_device(self.device) or self.device
        if muted:
            self.render.notice(f"{dev} is MUTED — no captions until you unmute it")
            if self.overlay:
                self.overlay.push_notice("source is muted — no audio")
            self._status(f"⚠ muted: {dev}")
        else:
            self.render.info("source unmuted — listening")
            if self.overlay:
                self.overlay.push_notice("")
            self._status(f"listening ({self._sink_label or dev})")

    def _on_device_change(self, why: str) -> None:
        # Without this the sink moving under us looks exactly like the meeting going
        # quiet: no error, no crash, captions simply stop.
        self.render.notice(f"audio device changed ({why}); recapturing")
        if self.overlay:
            self.overlay.push_notice("audio device changed; recapturing")

    # -- pipeline ----------------------------------------------------------

    def _worker_loop(self) -> None:
        assert self.pipeline is not None
        while not self.stop.is_set():
            try:
                block = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                upd = self.pipeline.push(block)
            except Exception:
                log.exception("pipeline error; continuing")
                continue
            if upd is None:
                continue
            if upd.committed_en:
                self.render.committed(upd.committed_en, upd.final_ru)
                if self.overlay:
                    self.overlay.push_committed(upd.committed_en)
                if self.on_caption:
                    self.on_caption(upd.committed_en, upd.final_ru)
            elif upd.partial_en:
                self.render.partial(upd.partial_en)
                if self.overlay:
                    self.overlay.push_partial(upd.partial_en)
                if self.on_partial:
                    self.on_partial(upd.partial_en)
            self._check_lag()

    def _check_lag(self) -> None:
        """Degrade visibly, never silently. A backlog means we are behind the meeting."""
        backlog = self.audio_q.qsize() * FRAME_SAMPLES / RATE
        if backlog > 5.0 and not self._lagging:
            self._lagging = True
            self.render.notice(f"falling behind ({backlog:.1f}s of audio queued)")
        elif backlog < 1.0 and self._lagging:
            self._lagging = False

    # -- lifecycle ---------------------------------------------------------

    def _status(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def start(self) -> None:
        """Load models and start capturing. Blocks for the model load (~4s, or a minute
        on first run) but does NOT run an event loop -- the caller owns that.

        Split out from run() so a GUI can call this on a worker thread and keep its
        window responsive; otherwise clicking Start would freeze the app for the whole
        load and look like a crash.
        """
        self._status("loading models…")
        self.render.info("loading models (first run downloads ~1.6GB)…")
        t0 = time.perf_counter()
        self.pipeline = Pipeline(self.cfg)
        self.render.info(f"models ready in {time.perf_counter()-t0:.1f}s")

        sink = default_sink()
        self.render.info(f"capturing {self.device}  (default sink: {sink})")
        self.render.info("listening — Ctrl-C to stop\n")

        self.capture = LoopbackCapture(
            on_block=self._on_block,
            device=self.device,
            on_device_change=self._on_device_change,
            on_mute_change=self._on_mute_change,
            # One shutdown flag for the whole app: Ctrl-C reaches parec before it reaches
            # capture.stop(), and without this the watchdog revives a reader we are in the
            # middle of quitting.
            stop_event=self.stop,
        )
        self.started_at = time.perf_counter()
        self._worker = threading.Thread(target=self._worker_loop, name="pipeline", daemon=True)
        self._worker.start()
        self.capture.start()
        self._sink_label = sink
        self._status(f"listening ({sink})")
        # Mute is reported by the capture supervisor's watchdog, not checked here: it
        # owns the state, fires on every transition in both directions, and its first
        # check lands within ~0.5s. Checking here as well just reports the same thing
        # twice.

    def run(self) -> int:
        self.start()
        try:
            if self.overlay:
                # Tk must own the main thread, so it takes over the idle loop. Everything
                # else (capture, pipeline) is already on its own thread.
                self.overlay.run()
            else:
                while not self.stop.is_set():
                    time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        return self.shutdown()

    def shutdown(self) -> int:
        self.stop.set()
        if self.capture:
            self.capture.stop()
        if self._worker:
            self._worker.join(timeout=5)

        # A live meeting has no end-of-file, but a Ctrl-C does: flush whatever is
        # buffered or the last thing anyone said is silently never shown.
        if self.pipeline:
            try:
                upd = self.pipeline.flush()
                if upd and upd.committed_en:
                    self.render.committed(upd.committed_en, upd.final_ru)
            except Exception:
                log.exception("error flushing final utterance")

        self.render.close()
        self._report()
        return 0

    def _report(self) -> None:
        elapsed = time.perf_counter() - self.started_at if self.started_at else 0
        audio_s = self.frames_in * FRAME_SAMPLES / RATE
        p = self.pipeline
        print()
        self.render.info(f"ran {elapsed:.0f}s, captured {audio_s:.0f}s of audio")
        if p:
            self.render.info(
                f"utterances {p.utterances}, forced {p.truncated_utterances}, "
                f"hallucinations cut {p.hallucinations_cut + p.asr.dropped_hallucinations}"
            )
        if self.capture and self.capture.respawns:
            self.render.info(f"capture respawns: {self.capture.respawns}")
        if self.frames_dropped:
            self.render.notice(f"DROPPED {self.frames_dropped} audio frames — words were lost")


def list_devices() -> int:
    from .capture import list_sources

    srcs = list_sources()
    print("\nSystem audio — what this machine is playing (cleanest signal):\n")
    print(f"  {'@DEFAULT_MONITOR@':<52} follows the default output  [default]")
    for s in (x for x in srcs if x.is_monitor):
        print(f"  {s.name:<52} {s.label.split(' · ', 1)[-1]}")

    mics = [x for x in srcs if not x.is_monitor]
    if mics:
        print("\nMicrophones — the room. Works, but expect lower accuracy:\n")
        for s in mics:
            print(f"  {s.name:<52} {s.description}")

    print(f"\ndefault sink: {default_sink()}")
    print("\nuse:  ru-en-captions --device <name>\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live RU->EN captions from system audio")
    ap.add_argument("--device", default="@DEFAULT_MONITOR@",
                    help="PulseAudio source (default: the default sink's monitor)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="check this machine can run it, and how fast")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--beam", type=int, default=5,
                    help="beam size (5 measured affordable: RTF ~0.4)")
    ap.add_argument("--min-chunk", type=float, default=1.0,
                    help="seconds of audio per ASR update")
    ap.add_argument("--show-source", action="store_true", help="also print the Russian")
    ap.add_argument("--gui", action="store_true",
                    help="open the control window (settings, start/stop, live captions)")
    ap.add_argument("--overlay", action="store_true",
                    help="show captions in an always-on-top bar as well as the terminal")
    ap.add_argument("--overlay-font-size", type=int, default=28, metavar="N")
    ap.add_argument("--overlay-opacity", type=float, default=0.85, metavar="0..1")
    ap.add_argument("--overlay-position", choices=("bottom", "top"), default="bottom")
    ap.add_argument("--overlay-lines", type=int, default=3, metavar="N",
                    help="finished sentences kept on screen, one per line (default 3)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    if args.list_devices:
        return list_devices()

    if args.selftest:
        from .selftest import run as run_selftest

        return run_selftest(model=args.model, beam=args.beam)

    if args.gui:
        from .gui import run as run_gui

        return run_gui(args)

    cfg = AsrConfig(model=args.model, beam_size=args.beam, min_chunk=args.min_chunk)
    app = App(cfg, args.device, args.show_source)

    if args.overlay:
        from .overlay import create as create_overlay

        app.overlay = create_overlay(
            args.overlay_font_size, args.overlay_opacity, args.overlay_position,
            app.stop, args.overlay_lines,
        )
        if app.overlay is None:
            app.render.notice("overlay unavailable; continuing with terminal output only")

    # Ctrl-C must work while Tk owns the main thread, where KeyboardInterrupt does not
    # reliably break out of mainloop(). Setting the event lets the UI poll notice and quit.
    signal.signal(signal.SIGTERM, lambda *_: app.stop.set())
    signal.signal(signal.SIGINT, lambda *_: app.stop.set())
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
