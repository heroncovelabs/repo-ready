"""Strip ANSI CSI and OSC terminal escape sequences from log text.

Pure standard library. ``strip_ansi`` removes:

- CSI sequences: ``ESC [`` followed by parameter bytes (``0x30``-``0x3F``),
  intermediate bytes (``0x20``-``0x2F``) and a final byte (``0x40``-``0x7E``),
  e.g. colour codes ``\\x1b[31m`` or cursor moves ``\\x1b[2K``.
- OSC sequences: ``ESC ]`` followed by a payload, terminated either by BEL
  (``\\x07``) or by the String Terminator ``ESC \\``, e.g. window titles
  ``\\x1b]0;title\\x07`` or hyperlinks ``\\x1b]8;;url\\x1b\\\\``.

Everything else is returned unchanged, including printable non-ASCII UTF-8
text. Sequences that are not terminated (a truncated CSI or OSC at the end of
the input, or an OSC that is cut off by a newline) are left in place rather
than silently swallowing the rest of the log. Non-``str`` input raises
``TypeError``.
"""

from __future__ import annotations

import re

__all__ = ["strip_ansi"]

# Parameter and intermediate bytes, then one final byte, after ``ESC [``.
_CSI_PATTERN = r"\x1b\[[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"
# ``ESC ]``, a payload without BEL/ESC/CR/LF, then BEL or ``ESC \``.
_OSC_PATTERN = r"\x1b\][^\x07\x1b\r\n]*(?:\x07|\x1b\\)"

_ANSI_RE = re.compile(f"{_CSI_PATTERN}|{_OSC_PATTERN}")


def strip_ansi(text: str) -> str:
    """Return ``text`` with CSI and OSC escape sequences removed.

    Raises ``TypeError`` if ``text`` is not a ``str`` (bytes are rejected
    rather than decoded implicitly).
    """
    if not isinstance(text, str):
        raise TypeError(f"strip_ansi expects str, got {type(text).__name__}")
    return _ANSI_RE.sub("", text)
