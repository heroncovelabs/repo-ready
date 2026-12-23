"""Strip ANSI CSI/OSC terminal escape sequences from log text.

Printable content (including non-ASCII UTF-8 text, newlines and tabs) is kept
unchanged.  Recognised sequences:

* CSI: ``ESC [`` (or U+009B) parameters, intermediates, one final byte.
* OSC: ``ESC ]`` (or U+009D) payload ended by BEL, ``ESC \\`` or U+009C.

An incomplete sequence (e.g. an unterminated OSC or a CSI without a final
byte) is dropped up to the end of the text by default, or raises
:class:`AnsiStripError` when ``strict=True``.  Non-string input raises
:class:`TypeError`.  Output is deterministic; only the standard library is used.
"""

from __future__ import annotations

import re

__all__ = ["AnsiStripError", "strip_ansi", "strip_ansi_bytes", "has_ansi"]


class AnsiStripError(ValueError):
    """Raised in strict mode for malformed or incomplete escape sequences."""


_CSI = r"(?:\x1b\[|\x9b)[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"
_OSC = r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
_COMPLETE = re.compile(f"{_CSI}|{_OSC}")
# Anything starting an escape that the complete patterns did not match.
_INCOMPLETE = re.compile(r"\x1b\[|\x9b|\x1b\]|\x9d")


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return text


def strip_ansi(text: str, *, strict: bool = False) -> str:
    """Return ``text`` with CSI and OSC escape sequences removed."""
    _check_text(text)
    if not isinstance(strict, bool):
        raise TypeError("strict must be bool")
    out: list[str] = []
    pos = 0
    while pos < len(text):
        m = _COMPLETE.search(text, pos)
        bad = _INCOMPLETE.search(text, pos)
        if bad is not None and (m is None or bad.start() < m.start()):
            if strict:
                raise AnsiStripError(f"incomplete escape sequence at index {bad.start()}")
            out.append(text[pos : bad.start()])
            return "".join(out)
        if m is None:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        pos = m.end()
    return "".join(out)


def has_ansi(text: str) -> bool:
    """Return True if ``text`` contains any CSI/OSC sequence (complete or not)."""
    _check_text(text)
    return _INCOMPLETE.search(text) is not None


def strip_ansi_bytes(data: bytes, *, strict: bool = False) -> str:
    """Decode strict UTF-8 ``data`` and strip escape sequences.

    Raises :class:`TypeError` for non-bytes input and :class:`ValueError`
    for invalid UTF-8.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"data must be bytes, got {type(data).__name__}")
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"data is not valid UTF-8: {exc}") from exc
    return strip_ansi(text, strict=strict)
