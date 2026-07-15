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
import subprocess
import threading
import tkinter as tk
from typing import List, Optional

from .asr import AsrConfig
from .capture import default_sink

log = logging.getLogger(__name__)

MODELS = ["large-v3-turbo", "large-v3", "medium", "small"]

BG = "#16171d"
FIELD = "#22242c"
FG = "#e8e9ed"
DIM = "#8a8f98"
ACCENT = "#4a9eff"


def list_monitor_sources() -> List[str]:
    """Monitors capture what you HEAR; plain sources are microphones."""
    out = ["@DEFAULT_MONITOR@"]
    try:
        p = subprocess.run(["pactl", "list", "sources", "short"],
                           capture_output=True, text=True, timeout=2)
        for line in p.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and ".monitor" in parts[1]:
                out.append(parts[1])
    except (subprocess.SubprocessError, OSError):
        pass
    return out


class ControlWindow:
    def __init__(self, defaults):
        self.stop_event = threading.Event()
        self._q: queue.Queue = queue.Queue()
        self.app = None
        self.overlay = None
        self._booting = False

        self.root = tk.Tk()
        self.root.title("RU→EN Captions")
        self.root.configure(bg=BG)
        self.root.minsize(560, 460)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build(defaults)
        self.root.after(80, self._pump)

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
        self.var_device = tk.StringVar(value=d.device)
        self.opt_device = self._menu_button(r, self.var_device, list_monitor_sources(), 34)
        self.opt_device.pack(side="left")
        tk.Label(r, text="monitors capture what you hear", bg=BG, fg=DIM,
                 font=("DejaVu Sans", 8)).pack(side="left", padx=8)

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
        self.txt.config(state="disabled")

    # -- thread-safe sinks (called from pipeline threads) ------------------

    def _status_cb(self, msg):
        self._q.put(("status", msg, None))

    def _caption_cb(self, en, ru):
        self._q.put(("caption", en, ru))

    def _pump(self):
        try:
            while True:
                kind, a, b = self._q.get_nowait()
                if kind == "status":
                    self.lbl_status.config(text=a)
                elif kind == "caption":
                    self.txt.config(state="normal")
                    if self.var_source.get() and b:
                        self.txt.insert("end", b.strip() + "\n", "ru")
                    self.txt.insert("end", a.strip() + "\n", "en")
                    self.txt.see("end")
                    self.txt.config(state="disabled")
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
            from .overlay import create as create_overlay

            self.overlay = create_overlay(
                self.var_font.get(), 0.85, "bottom", self.stop_event, 3,
                master=self.root, on_quit=self._stop,
            )
            if self.overlay:
                self.overlay.start_pump()

        self.app = App(cfg, self.var_device.get(), self.var_source.get(),
                       overlay=self.overlay, on_status=self._status_cb,
                       on_caption=self._caption_cb)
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
