"""Classify text line endings and normalize them to a target style.

Three line-ending styles are recognised:

* ``lf``: a bare line feed, ``"\\n"``.
* ``crlf``: a carriage return followed by a line feed, ``"\\r\\n"``.
* ``cr``: a bare carriage return, ``"\\r"``.

A ``"\\r\\n"`` pair always counts as one CRLF ending, never as a CR plus an LF.
:func:`classify_line_endings` reports the single style in use, ``mixed`` when
more than one style occurs, or ``none`` when the text has no line endings.
:func:`normalize_line_endings` rewrites every ending to the requested style and
leaves all other characters untouched, so the result is deterministic and
normalizing twice gives the same output as normalizing once.

Both ``str`` and ``bytes`` inputs are accepted; the output has the same type
as the input.  Any other input type raises :class:`TypeError` and an unknown
target style raises :class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

import re

__all__ = [
    "CR",
    "CRLF",
    "LF",
    "MIXED",
    "NONE",
    "TARGET_STYLES",
    "classify_line_endings",
    "count_line_endings",
    "normalize_line_endings",
]

LF = "lf"
CRLF = "crlf"
CR = "cr"
MIXED = "mixed"
NONE = "none"

TARGET_STYLES = (LF, CRLF, CR)

_SEQUENCES = {LF: "\n", CRLF: "\r\n", CR: "\r"}
_STR_PATTERN = re.compile("\r\n|\r|\n")
_BYTES_PATTERN = re.compile(b"\r\n|\r|\n")


def _check_text(text: object) -> str | bytes:
    if not isinstance(text, (str, bytes)):
        raise TypeError(f"text must be str or bytes, got {type(text).__name__}")
    return text


def _check_target(target: object) -> str:
    if not isinstance(target, str):
        raise TypeError(f"target must be str, got {type(target).__name__}")
    if target not in _SEQUENCES:
        allowed = ", ".join(TARGET_STYLES)
        raise ValueError(f"unknown target line ending {target!r}; expected one of: {allowed}")
    return target


def count_line_endings(text: str | bytes) -> dict[str, int]:
    """Return the number of ``lf``, ``crlf`` and ``cr`` endings in ``text``."""
    checked = _check_text(text)
    if isinstance(checked, bytes):
        crlf = checked.count(b"\r\n")
        cr_total = checked.count(b"\r")
        lf_total = checked.count(b"\n")
    else:
        crlf = checked.count("\r\n")
        cr_total = checked.count("\r")
        lf_total = checked.count("\n")
    return {CR: cr_total - crlf, CRLF: crlf, LF: lf_total - crlf}


def classify_line_endings(text: str | bytes) -> str:
    """Return ``lf``, ``crlf``, ``cr``, ``mixed`` or ``none`` for ``text``."""
    counts = count_line_endings(text)
    present = [style for style in TARGET_STYLES if counts[style] > 0]
    if not present:
        return NONE
    if len(present) > 1:
        return MIXED
    return present[0]


def normalize_line_endings(text: str | bytes, target: str) -> str | bytes:
    """Return ``text`` with every line ending rewritten to the ``target`` style."""
    checked = _check_text(text)
    sequence = _SEQUENCES[_check_target(target)]
    if isinstance(checked, bytes):
        return _BYTES_PATTERN.sub(sequence.encode("ascii"), checked)
    return _STR_PATTERN.sub(sequence, checked)
