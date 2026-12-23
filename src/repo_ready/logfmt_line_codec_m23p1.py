"""Encode and decode logfmt ``key=value`` log lines.

Pure standard library.  :func:`encode_logfmt` turns a mapping into one line:

- keys must match ``[A-Za-z_][A-Za-z0-9_.-]*``; anything else is rejected;
- values are converted with ``str`` (``bool`` becomes ``true``/``false``);
  ``str``, ``int`` and ``float`` are accepted, other types are rejected;
- a value is written bare when it is non-empty and only uses the characters
  ``A-Z a-z 0-9 _ . - / : + @``; otherwise it is double-quoted;
- inside quotes ``\\``, ``"``, newline, carriage return and tab are escaped
  as ``\\\\``, ``\\"``, ``\\n``, ``\\r`` and ``\\t``.  Other control
  characters cannot be represented and raise :class:`ValueError`.

:func:`decode_logfmt` parses a line back into a ``dict[str, str]`` in input
order.  It is strict: a token without ``=``, an invalid or duplicate key, an
unterminated quote, an unknown escape, raw control characters, or text glued
to a closing quote all raise :class:`ValueError`.  An empty bare value
(``key=``) decodes to ``""``.
"""

from __future__ import annotations

import re

__all__ = ["decode_logfmt", "encode_logfmt", "validate_key"]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_BARE_RE = re.compile(r"[A-Za-z0-9_.\-/:+@]+")

_ESCAPES_OUT = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_ESCAPES_IN = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}


def _is_control(ch: str) -> bool:
    return ord(ch) < 0x20 or ord(ch) == 0x7F


def validate_key(key: object) -> str:
    """Return ``key`` if it is a valid logfmt key, otherwise raise ValueError."""
    if not isinstance(key, str):
        raise ValueError(f"logfmt key must be a string, got {key!r}")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"invalid logfmt key: {key!r}")
    return key


def _format_value(value: object) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (str, int, float)):
        text = str(value)
    else:
        raise ValueError(f"unsupported logfmt value type: {type(value).__name__}")
    if text and _BARE_RE.fullmatch(text):
        return text
    parts: list[str] = []
    for ch in text:
        if ch in _ESCAPES_OUT:
            parts.append(_ESCAPES_OUT[ch])
        elif _is_control(ch):
            raise ValueError(f"control character {ord(ch):#04x} cannot be encoded")
        else:
            parts.append(ch)
    return '"' + "".join(parts) + '"'


def encode_logfmt(fields: dict[str, object]) -> str:
    """Encode ``fields`` as one logfmt line with keys in mapping order.

    Raises :class:`ValueError` for an invalid key, an unsupported value type
    or a control character in a value.  An empty mapping gives ``""``.
    """
    pairs = []
    for key, value in fields.items():
        validate_key(key)
        pairs.append(f"{key}={_format_value(value)}")
    return " ".join(pairs)


def _read_quoted(line: str, index: int) -> tuple[str, int]:
    """Read a quoted value whose opening quote is just before ``index``."""
    chars: list[str] = []
    size = len(line)
    while index < size:
        ch = line[index]
        if ch == '"':
            index += 1
            if index < size and line[index] != " ":
                raise ValueError(f"unexpected character after closing quote at position {index}")
            return "".join(chars), index
        if ch == "\\":
            if index + 1 >= size:
                raise ValueError("dangling escape at end of line")
            escaped = line[index + 1]
            if escaped not in _ESCAPES_IN:
                raise ValueError(f"unknown escape sequence: \\{escaped}")
            chars.append(_ESCAPES_IN[escaped])
            index += 2
            continue
        if _is_control(ch):
            raise ValueError(f"raw control character {ord(ch):#04x} inside quoted value")
        chars.append(ch)
        index += 1
    raise ValueError("unterminated quoted value")


def _read_bare(line: str, index: int) -> tuple[str, int]:
    start = index
    size = len(line)
    while index < size and line[index] != " ":
        ch = line[index]
        if ch == '"':
            raise ValueError(f"unexpected quote in bare value at position {index}")
        if _is_control(ch):
            raise ValueError(f"control character {ord(ch):#04x} in bare value")
        index += 1
    return line[start:index], index


def decode_logfmt(line: str) -> dict[str, str]:
    """Decode one logfmt line into a dict in input order.

    Runs of spaces separate pairs; leading and trailing spaces are ignored.
    Raises :class:`ValueError` for any malformed input, including duplicate keys.
    """
    if not isinstance(line, str):
        raise ValueError(f"logfmt line must be a string, got {line!r}")
    result: dict[str, str] = {}
    index = 0
    size = len(line)
    while True:
        while index < size and line[index] == " ":
            index += 1
        if index >= size:
            break
        start = index
        while index < size and line[index] not in "= ":
            index += 1
        key = line[start:index]
        if index >= size or line[index] != "=":
            raise ValueError(f"missing '=' after key {key!r} at position {index}")
        validate_key(key)
        if key in result:
            raise ValueError(f"duplicate logfmt key: {key!r}")
        index += 1
        if index < size and line[index] == '"':
            value, index = _read_quoted(line, index + 1)
        else:
            value, index = _read_bare(line, index)
        result[key] = value
    return result
