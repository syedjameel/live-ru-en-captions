"""Control window: pick settings, start/stop, watch captions.

Tkinter, like the overlay, and for the same reason: already present, no extra dependency.

Threading is the whole story here and it is easy to get wrong:

  * Tk owns the main thread and must never block. Loading Whisper takes ~4s (a minute on
    first run), so Start hands that to a worker thread. Doing it inline would freeze the
    window mid-click and look exactly like a crash.
  * Tk is not thread-safe. The pipeline threads call on_status/on_caption, so those push
    onto a queue that the UI drains via after(). Touching a widget from a worker thread
    "works" until it randomly does not.
  * One Tk root per process. This module owns it, so the overlay is created as a Toplevel
    child (see overlay.CaptionOverlay.owns_root).
"""

import logging
import queue
import threading
import time
import tkinter as tk
from typing import List, Optional, Tuple

from .asr import AsrConfig
from .capture import list_sources, resolve_device, source_muted

log = logging.getLogger(__name__)

MODELS = ["large-v3-turbo", "large-v3", "medium", "small"]

BG = "#16171d"
FIELD = "#22242c"
FG = "#e8e9ed"
FG_PARTIAL = "#8a8f98"   # same grey as the overlay: provisional text reads as provisional
DIM = "#8a8f98"
ACCENT = "#4a9eff"


DEFAULT_LABEL = "System audio · follows default output"


def device_choices() -> List[Tuple[str, str]]:
    """(label, pulse source name), monitors first, microphones after.

    Microphones are offered on purpose -- a Russian speaker in the room is a real case,
    and parec does not care which kind of source it reads. They are listed second, and
    labelled, because system audio is materially more accurate: a monitor tap is the
    clean digital signal, a mic adds room echo, AGC and everything else in the room.
    """
    mons, mics = [], []
    for s in list_sources():
        (mons if s.is_monitor else mics).append((s.label, s.name))
    return [(DEFAULT_LABEL, "@DEFAULT_MONITOR@")] + mons + mics


class ControlWindow:
    def __init__(self, defaults):
        self.stop_event = threading.Event()
        self._q: queue.Queue = queue.Queue()
        self.app = None
        self.overlay = None
        self._booting = False
        self._closing = False
        self._muted: Optional[bool] = None

        self.root = tk.Tk()
        self.root.title("RU→EN Captions")
        self.root.configure(bg=BG)
        self.root.minsize(560, 460)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build(defaults)
        self._device_hint(None)
        self.root.after(80, self._pump)
        threading.Thread(target=self._mute_watch_loop, daemon=True).start()

    # -- layout ------------------------------------------------------------

    def _menu_button(self, parent, var, values, width):
        """tk.OptionMenu, not ttk.Combobox.

        ttk widgets take their colours from the active theme and ignore most direct
        styling, so a Combobox renders bright white against this window whatever you tell
        it. The plain tk widget is less pretty but does what it is asked.
        """
        m = tk.OptionMenu(parent, var, *values)
        m.config(bg=FIELD, fg=FG, activebackground="#2f323c", activeforeground=FG,
                 relief="flat", highlightthickness=0, width=width, anchor="w",
                 font=("DejaVu Sans", 10))
        m["menu"].config(bg=FIELD, fg=FG, activebackground=ACCENT,
                         activeforeground="#0b0b0f", relief="flat")
        return m

    def _selected_name(self) -> str:
        return self._label_to_name.get(self.var_device.get(), "@DEFAULT_MONITOR@")

    def _mute_watch_loop(self):
        """Poll the selected source's mute state on a worker thread.

        The hint must react to the user unmuting in system settings, and it has to work
        before Start too -- when there is no capture supervisor running to tell us. Each
        check shells out to pactl, so it stays off the Tk thread and runs at 1s rather
        than at the UI's 80ms tick.
        """
        while not self._closing:
            name = self._selected_name()
            try:
                m = source_muted(resolve_device(name))
            except Exception:
                m = None
            self._q.put(("mute", name, m))
            time.sleep(1.0)

    def _device_hint(self, muted: Optional[bool] = None):
        """Say plainly what the chosen source will sound like.

        A mic is a legitimate choice -- someone speaking Russian in the room -- but it IS
        worse input, and that should come from us rather than be discovered as
        mysteriously worse captions.
        """
        name = self._selected_name()
        is_mic = name != "@DEFAULT_MONITOR@" and ".monitor" not in name

        # Mute first: it is the difference between "worse captions" and "no captions at
        # all", and it is invisible everywhere else.
        if muted:
            self.lbl_device_hint.config(
                text="⚠ this source is MUTED — unmute it or you will get no captions",
                fg="#e0574a")
        elif is_mic:
            self.lbl_device_hint.config(
                text="microphone: picks up the room — expect lower accuracy than system audio",
                fg="#d9a441")
        else:
            self.lbl_device_hint.config(
                text="system audio: captures what you hear — cleanest signal", fg=DIM)

    def _build(self, d):
        pad = {"padx": 14, "pady": 6}
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", **pad)

        def row(label):
            f = tk.Frame(top, bg=BG)
            f.pack(fill="x", pady=5)
            tk.Label(f, text=label, bg=BG, fg=DIM, width=7, anchor="w").pack(side="left")
            return f

        r = row("Audio")
        self._choices = device_choices()
        self._label_to_name = dict(self._choices)
        labels = [c[0] for c in self._choices]
        # Honour --device if it names a real source; otherwise fall back to the default.
        initial = next((lbl for lbl, n in self._choices if n == d.device), labels[0])
        self.var_device = tk.StringVar(value=initial)
        self.opt_device = self._menu_button(r, self.var_device, labels, 44)
        self.opt_device.pack(side="left")

        r2 = row("")
        self.lbl_device_hint = tk.Label(r2, text="", bg=BG, fg=DIM, anchor="w",
                                        font=("DejaVu Sans", 8))
        self.lbl_device_hint.pack(side="left")
        # Selecting a different source: show the mic/system hint immediately, and let the
        # watcher fill in mute state on its next tick rather than blocking the UI on pactl.
        self.var_device.trace_add("write", lambda *_: self._device_hint(self._muted))

        r = row("Model")
        self.var_model = tk.StringVar(value=d.model)
        self._menu_button(r, self.var_model, MODELS, 16).pack(side="left")
        tk.Label(r, text="turbo is the right default", bg=BG, fg=DIM,
                 font=("DejaVu Sans", 8)).pack(side="left", padx=8)

        r = row("Font")
        self.var_font = tk.IntVar(value=d.overlay_font_size)
        tk.Scale(r, from_=14, to=52, orient="horizontal", variable=self.var_font,
                 bg=BG, fg=FG, highlightthickness=0, troughcolor=FIELD, borderwidth=0,
                 activebackground=ACCENT, sliderrelief="flat", length=210,
                 font=("DejaVu Sans", 8)).pack(side="left")

        r = row("")
        self.var_overlay = tk.BooleanVar(value=True)
        tk.Checkbutton(r, text="Overlay on top", variable=self.var_overlay, bg=BG, fg=FG,
                       selectcolor="#22242c", activebackground=BG, activeforeground=FG,
                       highlightthickness=0).pack(side="left")
        # Both take effect immediately while running, not only at the next Start.
        self.var_overlay.trace_add("write", self._toggle_overlay)
        self.var_font.trace_add("write", self._resize_overlay)
        self.var_source = tk.BooleanVar(value=False)
        tk.Checkbutton(r, text="Show Russian", variable=self.var_source, bg=BG, fg=FG,
                       selectcolor="#22242c", activebackground=BG, activeforeground=FG,
                       highlightthickness=0).pack(side="left", padx=10)

        btns = tk.Frame(self.root, bg=BG)
        btns.pack(fill="x", padx=12, pady=(4, 8))
        self.btn_start = tk.Button(btns, text="Start", command=self._start, width=12,
                                   bg=ACCENT, fg="#0b0b0f", activebackground="#6fb2ff",
                                   relief="flat", font=("DejaVu Sans", 10, "bold"))
        self.btn_start.pack(side="left")
        self.btn_stop = tk.Button(btns, text="Stop", command=self._stop, width=12,
                                  bg="#2a2d36", fg=FG, activebackground="#3a3e49",
                                  relief="flat", state="disabled")
        self.btn_stop.pack(side="left", padx=8)

        self.lbl_status = tk.Label(self.root, text="idle", bg=BG, fg=DIM, anchor="w")
        self.lbl_status.pack(fill="x", padx=12)

        tk.Frame(self.root, bg="#2a2d36", height=1).pack(fill="x", padx=12, pady=8)

        wrap = tk.Frame(self.root, bg=BG)
        wrap.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        sb = tk.Scrollbar(wrap)
        sb.pack(side="right", fill="y")
        self.txt = tk.Text(wrap, bg="#0f1015", fg=FG, relief="flat", wrap="word",
                           yscrollcommand=sb.set, font=("DejaVu Sans", 11),
                           insertbackground=FG, height=10)
        self.txt.pack(fill="both", expand=True)
        sb.config(command=self.txt.yview)
        self.txt.tag_configure("ru", foreground=DIM, font=("DejaVu Sans", 9))
        self.txt.tag_configure("en", foreground=FG)
        self.txt.tag_configure("partial", foreground=FG_PARTIAL, font=("DejaVu Sans", 11, "italic"))

        # Marks where the provisional text begins. Everything before it is committed and
        # never touched again; from here to the end is the grey partial, rewritten in
        # place on every update -- the same shape the terminal gets from '\r'. Left
        # gravity so committed text inserted at the mark pushes it along rather than
        # landing inside the partial region.
        self.txt.mark_set("partial_start", "end-1c")
        self.txt.mark_gravity("partial_start", "left")
        self.txt.config(state="disabled")

    def _clear_partial(self):
        self.txt.delete("partial_start", "end-1c")

    def _show_partial(self, text: str):
        """Grey, volatile. Replaced wholesale -- it reshuffles because the sentence's
        meaning genuinely is not settled yet, and saying so is the point."""
        self.txt.config(state="normal")
        self._clear_partial()
        if text:
            self.txt.insert("end", text, "partial")
        self.txt.see("end")
        self.txt.config(state="disabled")

    def _show_committed(self, en: str, ru: Optional[str]):
        """White, permanent. The partial it grew out of is dropped first, so the grey
        line visibly firms up into white rather than being duplicated."""
        self.txt.config(state="normal")
        self._clear_partial()
        if self.var_source.get() and ru:
            self.txt.insert("end", ru.strip() + "\n", "ru")
        self.txt.insert("end", en.strip() + "\n", "en")
        self.txt.mark_set("partial_start", "end-1c")
        self.txt.see("end")
        self.txt.config(state="disabled")

    # -- thread-safe sinks (called from pipeline threads) ------------------

    def _status_cb(self, msg):
        self._q.put(("status", msg, None))

    def _caption_cb(self, en, ru):
        self._q.put(("caption", en, ru))

    def _partial_cb(self, en):
        self._q.put(("partial_text", en, None))

    def _pump(self):
        try:
            while True:
                kind, a, b = self._q.get_nowait()
                if kind == "status":
                    self.lbl_status.config(text=a)
                elif kind == "caption":
                    self._show_committed(a, b)
                elif kind == "partial_text":
                    self._show_partial(a)
                elif kind == "mute":
                    # Only refresh if it still describes what is selected -- a stale
                    # answer for a source the user has already moved on from would
                    # reintroduce exactly the staleness this fixes.
                    if a == self._selected_name() and b != self._muted:
                        self._muted = b
                        self._device_hint(b)
                elif kind == "booted":
                    self._booting = False
                    self.btn_stop.config(state="normal")
                elif kind == "failed":
                    self._booting = False
                    self.lbl_status.config(text=f"failed: {a}")
                    self._reset_buttons()
        except queue.Empty:
            pass
        self.root.after(80, self._pump)

    # -- lifecycle ---------------------------------------------------------

    def _make_overlay(self):
        from .overlay import create as create_overlay

        ov = create_overlay(
            self.var_font.get(), 0.85, "bottom", self.stop_event, 3,
            master=self.root, on_quit=self._stop,
        )
        if ov:
            ov.start_pump()
        return ov

    def _toggle_overlay(self, *_):
        """React while running, not only at Start.

        The checkbox used to be read once, in _start(), so unticking it mid-run did
        nothing at all -- the bar stayed on screen with no way to dismiss it short of
        stopping. Settings that are only sampled at launch are a lie the moment the
        window lets you change them afterwards.
        """
        if not self.app:
            return  # idle: the box is just a preference for the next Start
        want = self.var_overlay.get()
        if want and not self.overlay:
            self.overlay = self._make_overlay()
            self.app.overlay = self.overlay
        elif not want and self.overlay:
            # Detach from the pipeline BEFORE destroying, so the worker thread cannot
            # reach for a widget that is on its way out.
            ov, self.overlay = self.overlay, None
            self.app.overlay = None
            ov.close()

    def _resize_overlay(self, *_):
        if self.overlay:
            self.overlay.set_font_size(self.var_font.get())

    def _reset_buttons(self):
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.opt_device.config(state="normal")

    def _start(self):
        if self._booting or self.app:
            return
        self._booting = True
        self.btn_start.config(state="disabled")
        # Locked while running: switching the source mid-capture would need a full
        # restart of parec and the pipeline anyway.
        self.opt_device.config(state="disabled")
        self.stop_event.clear()
        self.lbl_status.config(text="loading models…")

        from .main import App

        cfg = AsrConfig(model=self.var_model.get())
        if self.var_overlay.get():
            self.overlay = self._make_overlay()

        # The dropdown shows a human label; parec needs the pulse source name.
        device = self._label_to_name.get(self.var_device.get(), "@DEFAULT_MONITOR@")
        self.app = App(cfg, device, self.var_source.get(),
                       overlay=self.overlay, on_status=self._status_cb,
                       on_caption=self._caption_cb, on_partial=self._partial_cb)
        self.app.stop = self.stop_event

        def boot():
            # On a worker thread: the model load must not freeze the window.
            try:
                self.app.start()
                self._q.put(("booted", None, None))
            except Exception as e:
                log.exception("start failed")
                self._q.put(("failed", str(e)[:90], None))

        threading.Thread(target=boot, daemon=True).start()

    def _stop(self):
        if not self.app:
            return
        self.lbl_status.config(text="stopping…")
        app, self.app = self.app, None
        ov, self.overlay = self.overlay, None

        def shut():
            try:
                app.shutdown()
            except Exception:
                log.exception("shutdown error")
            self._q.put(("status", "idle", None))

        threading.Thread(target=shut, daemon=True).start()
        if ov:
            ov.close()
        self._reset_buttons()

    def _on_close(self):
        self._closing = True
        self.stop_event.set()
        if self.app:
            self._stop()
        self.root.after(150, self.root.destroy)

    def run(self) -> int:
        self.root.mainloop()
        return 0


def run(defaults) -> int:
    import os

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("no display; use the CLI instead:  ru-en-captions --overlay")
        return 1
    try:
        return ControlWindow(defaults).run()
    except tk.TclError as e:
        print(f"GUI unavailable: {e}")
        return 1
