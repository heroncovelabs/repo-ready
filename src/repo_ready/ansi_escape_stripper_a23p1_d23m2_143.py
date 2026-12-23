"""Strip ANSI CSI and OSC terminal escape sequences from log text.

Supported sequences:

* CSI (``ESC [`` ... final byte): parameter bytes ``0x30-0x3F``, intermediate
  bytes ``0x20-0x2F`` and a final byte ``0x40-0x7E``. Covers colours, cursor
  movement, erase commands and private modes such as ``ESC [ ? 25 l``.
* OSC (``ESC ]`` ... terminator): terminated by BEL (``0x07``) or by the
  string terminator ``ESC \\``. Covers window titles and hyperlinks.

Everything else is left untouched, including printable UTF-8 text, newlines,
tabs and lone ``ESC`` characters that do not start a supported sequence.
An unterminated sequence at the end of the input is not a complete escape
sequence and is therefore preserved verbatim.
"""

from __future__ import annotations

import re

__all__ = ["strip_ansi"]

_ESCAPE_PATTERN = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # CSI sequence
    r"|\x1b\].*?(?:\x07|\x1b\\)",  # OSC sequence, BEL or ST terminated
    re.DOTALL,
)


def strip_ansi(text: str) -> str:
    """Return ``text`` with complete CSI and OSC escape sequences removed.

    Args:
        text: The log text to clean. Must be a ``str``.

    Returns:
        The text with every complete CSI/OSC sequence removed. All other
        characters, including non-ASCII UTF-8 text, are returned unchanged.

    Raises:
        TypeError: If ``text`` is not a ``str`` (bytes are rejected).
    """
    if not isinstance(text, str):
        raise TypeError(
            f"strip_ansi expects str, got {type(text).__name__}"
        )
    return _ESCAPE_PATTERN.sub("", text)
