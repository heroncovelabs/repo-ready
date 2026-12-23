"""Encode and decode single logfmt ``key=value`` log lines.

Format
------
A line is a sequence of pairs separated by one or more spaces or tabs.
Leading and trailing separators are ignored, as is one trailing ``\\n`` or
``\\r\\n`` line terminator when decoding.

Keys
    Must match ``[A-Za-z_][A-Za-z0-9_.-]*`` and must be unique in a line.
Bare values
    ``key=value``.  A bare value cannot contain separators, ``"``, ``=`` or
    control characters; a backslash in a bare value is literal.
Quoted values
    ``key="some value"``.  The escapes are ``\\"``, ``\\\\``, ``\\n``,
    ``\\r``, ``\\t`` and ``\\uXXXX`` (four hexadecimal digits, surrogate code
    points excluded).  Raw control characters are not allowed.
Empty values
    ``key=""``, ``key=`` and a bare ``key`` all decode to the empty string.

"Control characters" here means U+0000-U+001F, U+007F-U+009F, U+2028 and
U+2029.

The encoder keeps the mapping's iteration order, separates pairs with one
space, and quotes a value only when it is empty or contains a space, ``"``,
``=``, a backslash or a control character.  Decoding an encoded line returns
the original fields.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from collections.abc import Mapping

__all__ = ["LogfmtError", "decode_logfmt_line", "encode_logfmt_line"]

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_HEX4 = re.compile(r"[0-9A-Fa-f]{4}")
_SEPARATORS = " \t"
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_REVERSE_ESCAPES = {char: "\\" + code for code, char in _ESCAPES.items()}


class LogfmtError(ValueError):
    """Raised for an invalid key or a malformed logfmt line."""


def _is_control(char: str) -> bool:
    return char < " " or "\x7f" <= char <= "\x9f" or char in "\u2028\u2029"


def _escape(char: str) -> str:
    if char in _REVERSE_ESCAPES:
        return _REVERSE_ESCAPES[char]
    if _is_control(char):
        return f"\\u{ord(char):04x}"
    return char


def _encode_value(value: str) -> str:
    if value and not any(char in ' "=\\' or _is_control(char) for char in value):
        return value
    return '"' + "".join(_escape(char) for char in value) + '"'


def encode_logfmt_line(fields: Mapping[str, str]) -> str:
    """Encode ``fields`` as one logfmt line without a line terminator.

    Args:
        fields: Mapping of keys to string values.  An empty mapping encodes to
            the empty string.

    Returns:
        The pairs in the mapping's iteration order, separated by one space.

    Raises:
        TypeError: ``fields`` is not a mapping, or a key or value is not a
            ``str``.
        LogfmtError: A key is not a valid logfmt key.
    """
    if not isinstance(fields, Mapping):
        raise TypeError(f"fields must be a mapping, got {type(fields).__name__}")
    pairs = []
    for key, value in fields.items():
        if not isinstance(key, str):
            raise TypeError(f"key must be a str, got {type(key).__name__}")
        if not _KEY.fullmatch(key):
            raise LogfmtError(f"invalid key {key!r}")
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be a str, got {type(value).__name__}")
        pairs.append(f"{key}={_encode_value(value)}")
    return " ".join(pairs)


def _read_quoted(text: str, start: int) -> tuple[str, int]:
    """Decode the quoted value opening at ``start``; return it and its end."""
    chars: list[str] = []
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return "".join(chars), index + 1
        if _is_control(char):
            raise LogfmtError(f"raw control character at column {index + 1}")
        if char != "\\":
            chars.append(char)
            index += 1
            continue
        code = text[index + 1 : index + 2]
        if code in _ESCAPES:
            chars.append(_ESCAPES[code])
            index += 2
        elif code == "u":
            digits = text[index + 2 : index + 6]
            if not _HEX4.fullmatch(digits) or 0xD800 <= int(digits, 16) <= 0xDFFF:
                raise LogfmtError(f"invalid \\u escape at column {index + 1}")
            chars.append(chr(int(digits, 16)))
            index += 6
        elif code:
            raise LogfmtError(f"invalid escape at column {index + 1}")
        else:
            break
    raise LogfmtError(f"unterminated quoted value at column {start + 1}")


def _read_bare(text: str, start: int) -> tuple[str, int]:
    """Read the unquoted value beginning at ``start``; return it and its end."""
    index = start
    while index < len(text) and text[index] not in _SEPARATORS:
        char = text[index]
        if char in '"=' or _is_control(char):
            raise LogfmtError(f"unexpected {char!r} in bare value at column {index + 1}")
        index += 1
    return text[start:index], index


def decode_logfmt_line(line: str) -> dict[str, str]:
    """Decode one logfmt line into a dict in order of appearance.

    Args:
        line: The line, optionally ending in ``\\n`` or ``\\r\\n``.  A blank
            line decodes to an empty dict.

    Returns:
        A dict mapping each key to its decoded string value.

    Raises:
        TypeError: ``line`` is not a ``str``.
        LogfmtError: The line has an invalid or duplicate key, a malformed
            value or escape, or a raw control character.  Messages give
            1-based columns.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if line.endswith("\n"):
        line = line[:-1].removesuffix("\r")

    fields: dict[str, str] = {}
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
        if not _KEY.fullmatch(key):
            raise LogfmtError(f"invalid key {key!r} at column {start + 1}")
        if key in fields:
            raise LogfmtError(f"duplicate key {key!r} at column {start + 1}")

        value = ""
        if index < length and line[index] == "=":
            index += 1
            if line[index : index + 1] == '"':
                value, index = _read_quoted(line, index)
                if index < length and line[index] not in _SEPARATORS:
                    raise LogfmtError(f"expected a separator at column {index + 1}")
            else:
                value, index = _read_bare(line, index)
        fields[key] = value
    return fields
