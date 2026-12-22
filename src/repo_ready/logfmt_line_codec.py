"""Encode and decode single-line logfmt ``key=value`` records.

``encode_logfmt_line`` renders a mapping as one logfmt line.  Pairs keep the
mapping's insertion order and are separated by single spaces.  Keys must match
:data:`KEY_PATTERN`.  Values are written bare when they only contain characters
from ``[A-Za-z0-9_.\\-/:@+,]``; any other value is double-quoted, and quotes,
backslashes and non-printable characters are escaped.  ``bool`` values render as
``true``/``false``, integers as decimal, and finite floats via ``repr``.

``decode_logfmt_line`` parses such a line strictly and returns the fields as a
``dict[str, str]`` in order of appearance.  It rejects bare keys without ``=``,
invalid keys, duplicate keys, unterminated or malformed quoted values, unknown
escape sequences, and raw non-printable characters.  Pairs are separated by one
or more spaces; leading and trailing spaces are ignored.

Only the Python standard library is used; output is deterministic.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

__all__ = ["KEY_PATTERN", "LogfmtError", "decode_logfmt_line", "encode_logfmt_line"]

KEY_PATTERN = r"[A-Za-z_][A-Za-z0-9_.\-]*"

_KEY_RE = re.compile(KEY_PATTERN)
_BARE_VALUE_RE = re.compile(r"[A-Za-z0-9_.\-/:@+,]+")
_ENCODE_ESCAPES = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_DECODE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_UNICODE_ESCAPE_WIDTHS = {"u": 4, "U": 8}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_MAX_CODE_POINT = 0x10FFFF


class LogfmtError(ValueError):
    """Raised when a logfmt key, value or line is invalid."""


def encode_logfmt_line(fields: Mapping[str, object]) -> str:
    """Render ``fields`` as a single logfmt line.

    Values may be ``str``, ``int``, ``float`` or ``bool``.  Raises
    :class:`TypeError` for other types or non-string keys, and
    :class:`LogfmtError` for invalid keys, non-finite floats or lone surrogates.
    """
    if not isinstance(fields, Mapping):
        raise TypeError(f"fields must be a mapping, not {type(fields).__name__}")
    parts: list[str] = []
    for key, value in fields.items():
        if not isinstance(key, str):
            raise TypeError(f"logfmt keys must be str, not {type(key).__name__}")
        if _KEY_RE.fullmatch(key) is None:
            raise LogfmtError(f"invalid logfmt key: {key!r}")
        parts.append(f"{key}={_render_value(_format_value(value))}")
    return " ".join(parts)


def decode_logfmt_line(line: str) -> dict[str, str]:
    """Parse one logfmt ``line`` into a dict of string fields.

    Raises :class:`TypeError` if ``line`` is not a ``str`` and
    :class:`LogfmtError` if the line is malformed or repeats a key.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    fields: dict[str, str] = {}
    length = len(line)
    pos = 0
    while True:
        while pos < length and line[pos] == " ":
            pos += 1
        if pos == length:
            return fields
        key_end = pos
        while key_end < length and line[key_end] not in " =":
            key_end += 1
        if key_end == length or line[key_end] != "=":
            raise LogfmtError(f"missing '=' after key {line[pos:key_end]!r}")
        key = line[pos:key_end]
        if _KEY_RE.fullmatch(key) is None:
            raise LogfmtError(f"invalid logfmt key: {key!r}")
        if key in fields:
            raise LogfmtError(f"duplicate logfmt key: {key!r}")
        pos = key_end + 1
        if pos < length and line[pos] == '"':
            value, pos = _read_quoted(line, pos, key)
        else:
            value_end = pos
            while value_end < length and line[value_end] != " ":
                ch = line[value_end]
                if ch in '"\\' or not ch.isprintable():
                    raise LogfmtError(f"invalid character {ch!r} in unquoted value of {key!r}")
                value_end += 1
            value = line[pos:value_end]
            pos = value_end
        if pos < length and line[pos] != " ":
            raise LogfmtError(f"expected space after value of {key!r}")
        fields[key] = value


def _format_value(value: object) -> str:
    """Return the unquoted text form of a supported logfmt value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogfmtError(f"non-finite float cannot be encoded: {value!r}")
        return repr(float(value))
    if isinstance(value, str):
        return str(value)
    raise TypeError(f"unsupported logfmt value type: {type(value).__name__}")


def _render_value(text: str) -> str:
    """Return ``text`` bare when safe, otherwise as an escaped quoted string."""
    if _BARE_VALUE_RE.fullmatch(text):
        return text
    out = ['"']
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise LogfmtError(f"lone surrogate cannot be encoded: U+{code:04X}")
        if ch in _ENCODE_ESCAPES:
            out.append(_ENCODE_ESCAPES[ch])
        elif ch.isprintable():
            out.append(ch)
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    out.append('"')
    return "".join(out)


def _read_quoted(line: str, start: int, key: str) -> tuple[str, int]:
    """Parse the quoted value whose opening quote is at ``start``.

    Returns the decoded value and the index just past the closing quote.
    """
    length = len(line)
    out: list[str] = []
    pos = start + 1
    while True:
        if pos >= length:
            raise LogfmtError(f"unterminated quoted value for {key!r}")
        ch = line[pos]
        if ch == '"':
            return "".join(out), pos + 1
        if ch == "\\":
            if pos + 1 >= length:
                raise LogfmtError(f"unterminated escape in value of {key!r}")
            esc = line[pos + 1]
            if esc in _DECODE_ESCAPES:
                out.append(_DECODE_ESCAPES[esc])
                pos += 2
            elif esc in _UNICODE_ESCAPE_WIDTHS:
                width = _UNICODE_ESCAPE_WIDTHS[esc]
                digits = line[pos + 2 : pos + 2 + width]
                if len(digits) != width or any(c not in _HEX_DIGITS for c in digits):
                    raise LogfmtError(f"invalid \\{esc} escape in value of {key!r}")
                code = int(digits, 16)
                if code > _MAX_CODE_POINT or 0xD800 <= code <= 0xDFFF:
                    raise LogfmtError(f"invalid code point in value of {key!r}: U+{code:04X}")
                out.append(chr(code))
                pos += 2 + width
            else:
                raise LogfmtError(f"unknown escape \\{esc} in value of {key!r}")
        elif not ch.isprintable():
            raise LogfmtError(f"raw non-printable character {ch!r} in value of {key!r}")
        else:
            out.append(ch)
            pos += 1
