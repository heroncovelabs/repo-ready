"""Strip ANSI CSI and OSC terminal escape sequences from log text.

Only the Python standard library is used.  :func:`strip_ansi` removes:

``CSI`` sequences
    ``ESC [`` (or the 8-bit introducer ``U+009B``) followed by zero or more
    parameter bytes (``0x30``-``0x3F``), zero or more intermediate bytes
    (``0x20``-``0x2F``) and one final byte (``0x40``-``0x7E``).  Colours,
    cursor movement and erase commands are all CSI sequences.  A CSI cut off
    at the end of the text is removed as well.

``OSC`` sequences
    ``ESC ]`` (or the 8-bit introducer ``U+009D``) followed by a payload that
    ends at BEL (``0x07``), at the string terminator ``ESC \\`` (or ``U+009C``),
    or at the end of the line.  Window titles and OSC 8 hyperlinks are OSC
    sequences.  An OSC is never allowed to swallow a line break, so a stray
    ``ESC ]`` cannot erase the rest of a log.

Everything else is returned unchanged, including printable UTF-8, newlines,
tabs and other control characters.  Stripping is a single pass with no
backtracking across sequences, so the result is deterministic and
``strip_ansi(strip_ansi(text)) == strip_ansi(text)`` holds for all inputs.
Other escape sequences (for example ``ESC c`` or ``ESC 7``) are not CSI or
OSC and are left as they are.

Non-``str`` input raises :class:`TypeError`; bytes must be decoded first.
"""

import re

__all__ = ["strip_ansi"]

_CSI = r"(?:\x1b\[|\x9b)[\x30-\x3f]*[\x20-\x2f]*(?:[\x40-\x7e]|\Z)"
_OSC = (
    r"(?:\x1b\]|\x9d)"
    r"(?:(?!\x07|\x1b\\|\x9c|[\r\n]).)*"
    r"(?:\x07|\x1b\\|\x9c|\Z|(?=[\r\n]))"
)
_ANSI_RE = re.compile(f"{_CSI}|{_OSC}")


def strip_ansi(text: str) -> str:
    """Return ``text`` with CSI and OSC escape sequences removed.

    Raises :class:`TypeError` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"strip_ansi() expects str, not {type(text).__name__}")
    return _ANSI_RE.sub("", text)
