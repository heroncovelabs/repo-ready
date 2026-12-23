"""Encode and decode single logfmt ``key=value`` log lines.

Format
------
A line is a sequence of pairs separated by one or more spaces or tabs.
Leading and trailing separators are ignored, and one trailing ``\\n`` or
``\\r\\n`` is accepted by :func:`decode_line`.

``key``
    A bare key; it decodes to ``None``.
``key=``
    An empty value; it decodes to ``""``.
``key=value``
    An unquoted value.  It may not contain separators, ``"``, ``=`` or
    control characters.  Backslashes are literal.
``key="value"``
    A quoted value.  The only escapes are ``\\\\``, ``\\"``, ``\\n``,
    ``\\r``, ``\\t`` and ``\\uXXXX`` (exactly four hex digits; characters
    outside the Basic Multilingual Plane may be written as a surrogate
    pair).  Raw control characters are rejected.

Keys must match ``[A-Za-z_][A-Za-z0-9_.-]*`` and may appear once per line.
"Control characters" here means C0, DEL, C1, U+2028 and U+2029.  Lone
surrogates are rejected everywhere.

Decoding what :func:`encode_line` produced returns the original pairs in the
original order.
"""

import re
from collections.abc import Mapping

__all__ = ["LogfmtError", "decode_line", "encode_line", "is_valid_key"]

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_HEX4 = re.compile(r"[0-9A-Fa-f]{4}")
_SEPARATORS = " \t"
_DECODE_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
_ENCODE_ESCAPES = {char: "\\" + name for name, char in _DECODE_ESCAPES.items()}


class LogfmtError(ValueError):
    """Invalid logfmt input.

    ``column`` is the 1-based position of the problem in a decoded line, or
    ``None`` when the error arose while encoding.
    """

    def __init__(self, message: str, column: int | None = None) -> None:
        super().__init__(message if column is None else f"column {column}: {message}")
        self.column = column


def _is_surrogate(char: str) -> bool:
    return "\ud800" <= char <= "\udfff"


def _is_control(char: str) -> bool:
    return char < " " or "\x7f" <= char <= "\x9f" or char in "\u2028\u2029"


def is_valid_key(key: object) -> bool:
    """Return whether ``key`` is a string that is a valid logfmt key."""
    return isinstance(key, str) and _KEY.fullmatch(key) is not None


def _encode_value(value: str) -> str:
    """Return ``value`` as it appears after ``=``, quoting only when needed."""
    needs_quotes = not value
    parts = []
    for char in value:
        if _is_surrogate(char):
            raise LogfmtError(f"value contains a lone surrogate U+{ord(char):04X}")
        if char in _ENCODE_ESCAPES:
            parts.append(_ENCODE_ESCAPES[char])
            needs_quotes = True
        elif _is_control(char):
            parts.append(f"\\u{ord(char):04x}")
            needs_quotes = True
        else:
            parts.append(char)
            if char in " =":
                needs_quotes = True
    encoded = "".join(parts)
    return f'"{encoded}"' if needs_quotes else encoded


def encode_line(pairs: Mapping[str, str | None]) -> str:
    """Encode ``pairs`` as one logfmt line without a trailing newline.

    Pairs are written in the mapping's iteration order.  A ``None`` value is
    written as a bare key.  Raises ``TypeError`` when ``pairs`` is not a
    mapping or a value is neither ``str`` nor ``None``, and
    :class:`LogfmtError` for an invalid key or a value with a lone surrogate.
    """
    if not isinstance(pairs, Mapping):
        raise TypeError(f"pairs must be a mapping, got {type(pairs).__name__}")
    fields = []
    for key, value in pairs.items():
        if not is_valid_key(key):
            raise LogfmtError(f"invalid key {key!r}")
        if value is None:
            fields.append(key)
        elif isinstance(value, str):
            fields.append(f"{key}={_encode_value(value)}")
        else:
            raise TypeError(f"value for {key!r} must be str or None, got {type(value).__name__}")
    return " ".join(fields)


def _decode_unicode_escape(line: str, index: int) -> tuple[str, int]:
    """Decode the ``\\uXXXX`` escape (or surrogate pair) starting at ``index``.

    Returns the character and the index just past the escape.
    """
    column = index + 1
    match = _HEX4.match(line, index + 2)
    if match is None:
        raise LogfmtError("\\u escape needs four hex digits", column)
    code = int(match.group(), 16)
    end = match.end()
    if 0xD800 <= code <= 0xDBFF and line.startswith("\\u", end):
        low_match = _HEX4.match(line, end + 2)
        if low_match is not None:
            low = int(low_match.group(), 16)
            if 0xDC00 <= low <= 0xDFFF:
                combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                return chr(combined), low_match.end()
    if 0xD800 <= code <= 0xDFFF:
        raise LogfmtError("lone surrogate escape", column)
    return chr(code), end


def _decode_quoted(line: str, start: int) -> tuple[str, int]:
    """Decode the quoted value whose opening quote is at ``start``.

    Returns the value and the index just past the closing quote.
    """
    parts = []
    index = start + 1
    while index < len(line):
        char = line[index]
        if char == '"':
            return "".join(parts), index + 1
        if char == "\\":
            escape = line[index + 1 : index + 2]
            if not escape:
                break
            if escape == "u":
                decoded, index = _decode_unicode_escape(line, index)
                parts.append(decoded)
                continue
            if escape not in _DECODE_ESCAPES:
                raise LogfmtError(f"unknown escape: backslash followed by {escape!r}", index + 1)
            parts.append(_DECODE_ESCAPES[escape])
            index += 2
            continue
        if _is_control(char) or _is_surrogate(char):
            raise LogfmtError(f"raw character U+{ord(char):04X} in quoted value", index + 1)
        parts.append(char)
        index += 1
    raise LogfmtError("unterminated quoted value", start + 1)


def _decode_unquoted(line: str, start: int) -> tuple[str, int]:
    """Decode the unquoted value starting at ``start``."""
    index = start
    while index < len(line) and line[index] not in _SEPARATORS:
        char = line[index]
        if char in '"=' or _is_control(char) or _is_surrogate(char):
            raise LogfmtError(f"character {char!r} is not allowed in an unquoted value", index + 1)
        index += 1
    return line[start:index], index


def decode_line(line: str) -> dict[str, str | None]:
    """Decode one logfmt line into a dict that preserves pair order.

    A blank line decodes to ``{}``.  Raises ``TypeError`` when ``line`` is not
    a ``str`` and :class:`LogfmtError` for malformed input, an invalid key or
    a duplicate key.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if line.endswith("\n"):
        line = line[:-1].removesuffix("\r")

    pairs: dict[str, str | None] = {}
    index = 0
    length = len(line)
    while index < length:
        if line[index] in _SEPARATORS:
            index += 1
            continue

        start = index
        while index < length and line[index] != "=" and line[index] not in _SEPARATORS:
            index += 1
        key = line[start:index]
        if not is_valid_key(key):
            raise LogfmtError(f"invalid key {key!r}", start + 1)
        if key in pairs:
            raise LogfmtError(f"duplicate key {key!r}", start + 1)

        value: str | None = None
        if index < length and line[index] == "=":
            index += 1
            if line.startswith('"', index):
                value, index = _decode_quoted(line, index)
                if index < length and line[index] not in _SEPARATORS:
                    raise LogfmtError("expected a separator after closing quote", index + 1)
            else:
                value, index = _decode_unquoted(line, index)
        pairs[key] = value
    return pairs
