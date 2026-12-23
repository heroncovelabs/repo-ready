"""Encode and decode logfmt ``key=value`` log lines (strict, deterministic)."""

from __future__ import annotations

import math
import re
from typing import Mapping, Sequence, Union

__all__ = ["LogfmtError", "validate_key", "encode_line", "decode_line"]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_WS = " \t"
_SIMPLE_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
_ENCODE_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}

Value = Union[str, int, float, bool, None]
Pairs = Union[Mapping[str, Value], Sequence[tuple[str, Value]]]


class LogfmtError(ValueError):
    """Raised for any invalid logfmt input or unencodable data."""


def validate_key(key: str) -> str:
    """Return ``key`` if valid, else raise LogfmtError."""
    if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
        raise LogfmtError(f"invalid key: {key!r}")
    return key


def _value_text(value: Value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogfmtError(f"non-finite float: {value!r}")
        return repr(value)
    raise LogfmtError(f"unsupported value type: {type(value).__name__}")


def _quote(text: str) -> str:
    out = []
    for ch in text:
        if ch in _ENCODE_ESCAPES:
            out.append(_ENCODE_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _needs_quotes(text: str) -> bool:
    return any(
        ch in ' \t="\\' or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text
    )


def encode_line(pairs: Pairs) -> str:
    """Encode pairs (mapping or sequence of tuples) in given order."""
    items = list(pairs.items()) if isinstance(pairs, Mapping) else list(pairs)
    seen: set[str] = set()
    parts = []
    for item in items:
        if not isinstance(item, tuple) or len(item) != 2:
            raise LogfmtError(f"invalid pair: {item!r}")
        key, value = item
        validate_key(key)
        if key in seen:
            raise LogfmtError(f"duplicate key: {key!r}")
        seen.add(key)
        text = _value_text(value)
        if _needs_quotes(text):
            text = _quote(text)
        parts.append(f"{key}={text}")
    return " ".join(parts)


def _parse_quoted(line: str, pos: int) -> tuple[str, int]:
    """Parse a quoted string starting after the opening quote."""
    out = []
    n = len(line)
    while pos < n:
        ch = line[pos]
        if ch == '"':
            return "".join(out), pos + 1
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise LogfmtError("raw control character in quoted value")
        if ch != "\\":
            out.append(ch)
            pos += 1
            continue
        pos += 1
        if pos >= n:
            break
        esc = line[pos]
        if esc in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[esc])
            pos += 1
        elif esc == "u":
            hexs = line[pos + 1 : pos + 5]
            if len(hexs) != 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", hexs):
                raise LogfmtError("invalid \\u escape")
            code = int(hexs, 16)
            if 0xD800 <= code <= 0xDFFF:
                raise LogfmtError("surrogate in \\u escape")
            out.append(chr(code))
            pos += 5
        else:
            raise LogfmtError(f"invalid escape: \\{esc}")
    raise LogfmtError("unterminated quoted value")


def decode_line(line: str) -> dict[str, str]:
    """Decode one logfmt line into an ordered dict of str values."""
    if not isinstance(line, str):
        raise LogfmtError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogfmtError("line must not contain newlines")
    result: dict[str, str] = {}
    pos, n = 0, len(line)
    while True:
        while pos < n and line[pos] in _WS:
            pos += 1
        if pos >= n:
            return result
        start = pos
        while pos < n and line[pos] not in _WS and line[pos] != "=":
            pos += 1
        key = line[start:pos]
        validate_key(key)
        if pos >= n or line[pos] != "=":
            raise LogfmtError(f"missing '=' after key {key!r}")
        if key in result:
            raise LogfmtError(f"duplicate key: {key!r}")
        pos += 1
        if pos < n and line[pos] == '"':
            value, pos = _parse_quoted(line, pos + 1)
            if pos < n and line[pos] not in _WS:
                raise LogfmtError(f"unexpected text after quoted value of {key!r}")
        else:
            vstart = pos
            while pos < n and line[pos] not in _WS:
                if line[pos] in '="':
                    raise LogfmtError(f"unquoted value of {key!r} has {line[pos]!r}")
                pos += 1
            value = line[vstart:pos]
            if "\\" in value or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
                raise LogfmtError(f"unquoted value of {key!r} needs quoting")
        result[key] = value
