"""Strip ANSI CSI and OSC terminal escape sequences from log text.

Sequences follow ECMA-48, in both their 7-bit (``ESC [``, ``ESC ]``) and 8-bit
(``U+009B``, ``U+009D``) forms:

* CSI: introducer, parameter bytes ``0x30-0x3F``, intermediate bytes
  ``0x20-0x2F`` and one final byte ``0x40-0x7E`` (colors, cursor movement,
  line erasing, private modes).
* OSC: introducer, a payload free of control characters, and a terminator:
  ``BEL``, ``ESC \\`` or ``U+009C`` (window titles, hyperlinks).  The visible
  text of an ``OSC 8`` hyperlink sits between two sequences and is kept.

Truncated input never swallows the text that follows it:

* a CSI sequence with no final byte is removed up to the first character that
  cannot belong to it, so line feeds and non-ASCII text survive;
* an OSC sequence with no terminator loses only its introducer, and its payload
  is kept as ordinary text.

Everything else is returned unchanged, including UTF-8 text, whitespace, other
control characters and escape sequences that are neither CSI nor OSC.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re

__all__ = ["strip_ansi_escapes"]

_ESCAPE_RE = re.compile(
    r"""
    (?:\x1b\[|\x9b)        # CSI introducer
    [0-?]*                 # parameter bytes
    [ -/]*                 # intermediate bytes
    [@-~]?                 # final byte, absent when truncated
    |
    (?:\x1b\]|\x9d)        # OSC introducer
    (?:
        [^\x00-\x1f\x7f-\x9f]*      # payload
        (?:\x07|\x1b\\|\x9c)        # terminator
    )?                     # only the introducer goes when unterminated
    """,
    re.VERBOSE,
)


def strip_ansi_escapes(text: str) -> str:
    """Return ``text`` with ANSI CSI and OSC escape sequences removed.

    ``text`` must already be decoded; ``bytes`` raise :class:`TypeError`.
    """
    return _ESCAPE_RE.sub("", text)
