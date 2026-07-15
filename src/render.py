"""Terminal renderer for the two-tier caption.

Committed English scrolls up as permanent lines and is never touched again -- that is
the whole point of the commit policy, and the renderer should make it structurally
impossible to violate. The grey partial lives on a single line at the bottom that gets
overwritten in place.
"""

import shutil
import sys
from typing import Optional

GREY = "\033[90m"
WHITE = "\033[97m"
DIM = "\033[2m"
YELLOW = "\033[33m"
RESET = "\033[0m"
CLEAR_LINE = "\033[2K\r"


class Renderer:
    def __init__(self, stream=None, show_source: bool = False):
        self.out = stream or sys.stdout
        self.show_source = show_source
        self._partial_shown = False

    def _width(self) -> int:
        return max(40, shutil.get_terminal_size((100, 24)).columns - 4)

    def _clear_partial(self) -> None:
        if self._partial_shown:
            self.out.write(CLEAR_LINE)
            self._partial_shown = False

    def partial(self, text: str) -> None:
        """Grey, volatile. Rewritten in place; may reshuffle as evidence arrives."""
        if not text:
            return
        self._clear_partial()
        w = self._width()
        line = text if len(text) <= w else "…" + text[-(w - 1) :]
        self.out.write(f"{GREY}  {line}{RESET}\r")
        self.out.flush()
        self._partial_shown = True

    def committed(self, english: str, source: Optional[str] = None) -> None:
        """White, permanent. Printed once, never rewritten."""
        self._clear_partial()
        if self.show_source and source:
            self.out.write(f"{DIM}  ru  {source.strip()}{RESET}\n")
        self.out.write(f"{WHITE}  {english.strip()}{RESET}\n")
        self.out.flush()

    def notice(self, msg: str) -> None:
        """Operational events the user must see -- e.g. the audio device changing under
        us, which otherwise looks like the captions just stopped for no reason."""
        self._clear_partial()
        self.out.write(f"{YELLOW}  ⚠ {msg}{RESET}\n")
        self.out.flush()

    def info(self, msg: str) -> None:
        self._clear_partial()
        self.out.write(f"{DIM}  {msg}{RESET}\n")
        self.out.flush()

    def close(self) -> None:
        self._clear_partial()
        self.out.flush()
