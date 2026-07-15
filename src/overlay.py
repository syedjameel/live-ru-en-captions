"""Always-on-top caption overlay.

A borderless, semi-transparent subtitle bar that floats above every other window, so you
can read the translation while looking at the meeting rather than at a terminal.

Tkinter, deliberately: it is already in the venv (no extra dependency, no sudo for
python3-tk), and this is a coloured box with two labels in it -- reaching for Qt would add
~100MB to install a text widget.

X11 only in practice. Wayland does not let an ordinary client force itself above other
windows, by design; there the window will simply behave like a normal one. This box is
X11 (XDG_SESSION_TYPE=x11), where it works properly.

Two properties matter and are easy to get wrong:
  * it must never take focus, or you would be typing into the captions instead of the
    meeting. overrideredirect(True) makes the window unmanaged, which gets us that.
  * it must be driven from the Tk thread only. Tk is not thread-safe, so the pipeline
    thread hands text over through a queue and the UI polls it.
"""

import logging
import queue
import threading
from typing import List, Optional

log = logging.getLogger(__name__)

BG = "#0b0b0f"
FG_COMMITTED = "#ffffff"
FG_PARTIAL = "#8a8f98"

# One utterance per line, matching the terminal. Bounded two ways, because either alone
# fails: a line count alone lets three long sentences swallow the screen, and a character
# budget alone can leave one unreadable wall of text.
MAX_LINES = 3
MAX_COMMITTED_CHARS = 260


class CaptionOverlay:
    """Subtitle bar. push_*() is thread-safe; everything else runs on the Tk thread."""

    def __init__(
        self,
        font_size: int = 28,
        opacity: float = 0.85,
        position: str = "bottom",
        stop_event: Optional[threading.Event] = None,
        max_lines: int = MAX_LINES,
        master=None,
        on_quit=None,
    ):
        import tkinter as tk

        self.tk = tk
        self.font_size = font_size
        self.position = position
        self.max_lines = max(1, max_lines)
        self.stop_event = stop_event or threading.Event()
        self.on_quit = on_quit
        self._closed = False
        self._q: queue.Queue = queue.Queue()
        self._lines: List[str] = []   # one committed utterance each, newest last
        self._partial = ""
        self._drag = (0, 0)

        # A process gets exactly one Tk root. When the GUI owns it we must be a Toplevel
        # child; a second Tk() breaks in confusing ways (dead widgets, two event loops
        # fighting over the main thread).
        self.owns_root = master is None
        self.root = tk.Tk() if self.owns_root else tk.Toplevel(master)
        self.root.title("captions")
        self.root.configure(bg=BG)

        # Unmanaged window: no decorations, and -- the point -- it never takes focus, so
        # keystrokes keep going to the meeting.
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", opacity)
        except Exception:
            pass  # no compositor; opaque is fine

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.width = int(sw * 0.86)
        wrap = self.width - 40

        frame = tk.Frame(self.root, bg=BG, padx=20, pady=14)
        frame.pack(fill="both", expand=True)

        self.lbl_committed = tk.Label(
            frame, text="", font=("DejaVu Sans", font_size, "bold"),
            fg=FG_COMMITTED, bg=BG, wraplength=wrap, justify="left", anchor="w",
        )
        self.lbl_committed.pack(fill="x")

        self.lbl_partial = tk.Label(
            frame, text="", font=("DejaVu Sans", max(12, int(font_size * 0.72))),
            fg=FG_PARTIAL, bg=BG, wraplength=wrap, justify="left", anchor="w",
        )
        self.lbl_partial.pack(fill="x")

        x = (sw - self.width) // 2
        y = sh - int(sh * 0.22) if position == "bottom" else int(sh * 0.04)
        self.root.geometry(f"{self.width}x120+{x}+{y}")

        # Draggable: the bar sits where it sits, and any fixed choice is wrong for someone.
        for w in (frame, self.lbl_committed, self.lbl_partial):
            w.bind("<Button-1>", self._grab)
            w.bind("<B1-Motion>", self._move)
            w.bind("<Button-3>", self._menu)

        # Right-click menu: the bar has no titlebar (that is what keeps it from stealing
        # focus), so this is the only place to put controls on it.
        self._popup = tk.Menu(self.root, tearoff=0)
        self._popup.add_command(label="Quit", command=self._quit)

        self._set_text("", "waiting for audio…")

    def _menu(self, e):
        try:
            self._popup.tk_popup(e.x_root, e.y_root)
        finally:
            self._popup.grab_release()

    def _quit(self):
        if self.on_quit:
            self.on_quit()
        else:
            self.stop_event.set()

    # -- thread-safe input -------------------------------------------------

    def push_committed(self, text: str) -> None:
        self._q.put(("committed", text))

    def push_partial(self, text: str) -> None:
        self._q.put(("partial", text))

    def push_notice(self, text: str) -> None:
        self._q.put(("notice", text))

    # -- tk thread ---------------------------------------------------------

    def _grab(self, e):
        self._drag = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())

    def _move(self, e):
        self.root.geometry(f"+{e.x_root - self._drag[0]}+{e.y_root - self._drag[1]}")

    def _set_text(self, committed: str, partial: str) -> None:
        self.lbl_committed.config(text=committed)
        self.lbl_partial.config(text=partial)
        self.root.update_idletasks()
        h = self.root.winfo_reqheight()
        self.root.geometry(f"{self.width}x{h}+{self.root.winfo_x()}+{self.root.winfo_y()}")

    def _pump(self) -> None:
        # after() callbacks outlive destroy(): one is always in flight when the bar is
        # closed, and it would fire against dead widgets. Bail before touching anything.
        if self._closed:
            return
        if self.stop_event.is_set():
            # Only tear down the event loop if it is ours. As a Toplevel, quit() would
            # kill the GUI's loop out from under it.
            if self.owns_root:
                self.root.quit()
            else:
                self.close()
            return
        try:
            while True:
                kind, text = self._q.get_nowait()
                if kind == "committed":
                    # One utterance per line, like the terminal does. Concatenating them
                    # into a paragraph runs sentences together and is much harder to read
                    # at a glance -- which is the entire point of the bar.
                    text = text.strip()
                    if text:
                        self._lines.append(text)
                    # Drop from the top: a caption bar is not a transcript, only the
                    # recent tail is useful. The terminal keeps the full history.
                    while len(self._lines) > self.max_lines or (
                        len(self._lines) > 1
                        and sum(len(x) for x in self._lines) > MAX_COMMITTED_CHARS
                    ):
                        self._lines.pop(0)
                    self._partial = ""
                elif kind == "partial":
                    self._partial = text
                elif kind == "notice":
                    self._partial = f"⚠ {text}"
        except queue.Empty:
            pass

        self._set_text("\n".join(self._lines), self._partial)
        # Re-assert topmost: a newly-mapped fullscreen window can otherwise end up above.
        try:
            self.root.attributes("-topmost", True)
        except Exception:
            pass
        self.root.after(100, self._pump)

    def start_pump(self) -> None:
        """Begin polling. Use this when someone else owns the mainloop."""
        self.root.after(100, self._pump)

    def close(self) -> None:
        """Tear the bar down WITHOUT touching stop_event.

        The event is shared with the app, so setting it here would stop capture as well --
        turning the overlay off is a view change, not a shutdown.
        """
        self._closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def set_font_size(self, n: int) -> None:
        if self._closed:
            return
        self.font_size = n
        try:
            self.lbl_committed.config(font=("DejaVu Sans", n, "bold"))
            self.lbl_partial.config(font=("DejaVu Sans", max(12, int(n * 0.72))))
        except Exception:
            pass

    def run(self) -> None:
        """Own the main thread until stop_event is set. Tk requires this.

        Only valid when we created the root; under a GUI, call start_pump() instead and
        let its mainloop drive us.
        """
        self.start_pump()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.stop_event.set()
        finally:
            self.close()


def create(font_size: int, opacity: float, position: str,
           stop_event: threading.Event,
           max_lines: int = MAX_LINES,
           master=None, on_quit=None) -> Optional["CaptionOverlay"]:
    """Build the overlay, or return None with a clear reason.

    Never fatal: a missing display or toolkit should cost you the overlay, not the
    captions -- the terminal output is the same either way.
    """
    import os

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        log.warning("no DISPLAY; overlay disabled")
        return None
    try:
        import tkinter  # noqa: F401
    except ImportError:
        log.warning("tkinter missing (apt install python3-tk); overlay disabled")
        return None
    try:
        return CaptionOverlay(font_size, opacity, position, stop_event, max_lines,
                              master=master, on_quit=on_quit)
    except Exception as e:
        log.warning("overlay unavailable (%s); continuing without it", e)
        return None
