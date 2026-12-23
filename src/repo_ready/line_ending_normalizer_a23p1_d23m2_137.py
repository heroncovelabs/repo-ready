"""Classify and normalize text line endings deterministically."""

from __future__ import annotations

import re

__all__ = ["STYLES", "classify_line_endings", "normalize_line_endings"]

STYLES = ("lf", "crlf", "cr")
_NEWLINES = {"lf": "\n", "crlf": "\r\n", "cr": "\r"}
_BREAK = re.compile(r"\r\n|\r|\n")


def classify_line_endings(text: str) -> str:
    """Return ``"none"``, ``"lf"``, ``"crlf"``, ``"cr"`` or ``"mixed"``."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    kinds = {
        {"\n": "lf", "\r\n": "crlf", "\r": "cr"}[m.group()]
        for m in _BREAK.finditer(text)
    }
    if not kinds:
        return "none"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "mixed"


def normalize_line_endings(text: str, target: str = "lf") -> str:
    """Convert every line break in ``text`` to the ``target`` style."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(target, str) or target not in _NEWLINES:
        raise ValueError(f"target must be one of {STYLES}, got {target!r}")
    return _BREAK.sub(_NEWLINES[target].replace("\\", "\\\\"), text)
