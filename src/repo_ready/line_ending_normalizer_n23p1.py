"""Classify and normalize the line endings of text.

Three line terminators are recognised:

* ``lf``: a line feed (``\\n``) that does not follow a carriage return.
* ``crlf``: a carriage return followed by a line feed (``\\r\\n``).
* ``cr``: a carriage return (``\\r``) that is not followed by a line feed.

Text using exactly one of these is classified by that name, text using two or
more is ``mixed``, and text with no terminator is ``none``.  Other characters
that :meth:`str.splitlines` treats as breaks (form feed, ``U+2028`` and so on)
are ordinary content and are left untouched.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

__all__ = [
    "TARGET_STYLES",
    "classify_line_endings",
    "count_line_endings",
    "normalize_line_endings",
]

_TERMINATORS = {"lf": "\n", "crlf": "\r\n", "cr": "\r"}

TARGET_STYLES = tuple(_TERMINATORS)


def _require_str(value: object, name: str) -> None:
    """Raise :class:`TypeError` unless ``value`` is a string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")


def count_line_endings(text: str) -> dict[str, int]:
    """Count each kind of line terminator in ``text``.

    Returns a dict with the keys ``lf``, ``crlf`` and ``cr``, in that order.
    A ``\\r\\n`` pair counts once, as ``crlf``.

    Raises :class:`TypeError` if ``text`` is not a string.
    """
    _require_str(text, "text")
    crlf = text.count("\r\n")
    return {
        "lf": text.count("\n") - crlf,
        "crlf": crlf,
        "cr": text.count("\r") - crlf,
    }


def classify_line_endings(text: str) -> str:
    """Return ``"lf"``, ``"crlf"``, ``"cr"``, ``"mixed"`` or ``"none"``.

    Raises :class:`TypeError` if ``text`` is not a string.
    """
    found = [style for style, count in count_line_endings(text).items() if count]
    if not found:
        return "none"
    if len(found) > 1:
        return "mixed"
    return found[0]


def normalize_line_endings(text: str, target: str) -> str:
    """Return ``text`` with every line terminator converted to ``target``.

    ``target`` is one of :data:`TARGET_STYLES` (case-sensitive).  No terminator
    is added or removed, so a missing final newline stays missing.

    Raises :class:`TypeError` if either argument is not a string, and
    :class:`ValueError` if ``target`` is not a supported style.
    """
    _require_str(text, "text")
    _require_str(target, "target")
    if target not in _TERMINATORS:
        expected = ", ".join(TARGET_STYLES)
        raise ValueError(f"unknown target style {target!r}; expected one of: {expected}")
    # CRLF must be collapsed first so that it is not treated as CR plus LF.
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return unified.replace("\n", _TERMINATORS[target])
