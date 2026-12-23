"""Encode and decode logfmt ``key=value`` log lines."""

from __future__ import annotations

import re
from typing import Mapping, Union

__all__ = ["LogfmtError", "encode_line", "decode_line", "validate_key"]

Value = Union[str, int, float, bool, None]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_ENCODE_ESCAPES = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_WS = " \t"


class LogfmtError(ValueError):
    """Raised for invalid logfmt input or unencodable data."""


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
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return value
    raise LogfmtError(f"unsupported value type: {type(value).__name__}")


def _encode_value(value: Value) -> str:
    text = _value_text(value)
    for ch in text:
        if ord(ch) < 0x20 and ch not in _ENCODE_ESCAPES or ord(ch) == 0x7F:
            raise LogfmtError(f"control character not encodable: {ch!r}")
    if text and not any(c in text for c in ' \t="\\\n\r'):
        return text
    return '"' + "".join(_ENCODE_ESCAPES.get(c, c) for c in text) + '"'


def encode_line(pairs: Mapping[str, Value]) -> str:
    """Encode a mapping into one logfmt line, preserving insertion order."""
    if not isinstance(pairs, Mapping):
        raise LogfmtError("pairs must be a mapping")
    return " ".join(f"{validate_key(k)}={_encode_value(v)}" for k, v in pairs.items())


def decode_line(line: str) -> dict[str, str]:
    """Decode one logfmt line into an ordered dict of strings."""
    if not isinstance(line, str):
        raise LogfmtError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogfmtError("line must not contain newlines")
    result: dict[str, str] = {}
    i, n = 0, len(line)
    while i < n:
        if line[i] in _WS:
            i += 1
            continue
        start = i
        while i < n and line[i] not in _WS and line[i] != "=":
            i += 1
        key = line[start:i]
        if i >= n or line[i] != "=":
            raise LogfmtError(f"missing '=' after key {key!r}")
        validate_key(key)
        if key in result:
            raise LogfmtError(f"duplicate key: {key!r}")
        i += 1
        if i < n and line[i] == '"':
            i += 1
            out: list[str] = []
            while True:
                if i >= n:
                    raise LogfmtError("unterminated quoted value")
                ch = line[i]
                if ch == '"':
                    i += 1
                    break
                if ch == "\\":
                    if i + 1 >= n:
                        raise LogfmtError("dangling escape")
                    esc = line[i + 1]
                    if esc not in _ESCAPES:
                        raise LogfmtError(f"unknown escape: \\{esc}")
                    out.append(_ESCAPES[esc])
                    i += 2
                    continue
                if ord(ch) < 0x20 and ch != "\t" or ord(ch) == 0x7F:
                    raise LogfmtError(f"control character in value: {ch!r}")
                out.append(ch)
                i += 1
            if i < n and line[i] not in _WS:
                raise LogfmtError("unexpected character after closing quote")
            result[key] = "".join(out)
        else:
            vstart = i
            while i < n and line[i] not in _WS:
                if line[i] in '"=\\' or ord(line[i]) < 0x20 or ord(line[i]) == 0x7F:
                    raise LogfmtError(f"invalid character in bare value: {line[i]!r}")
                i += 1
            result[key] = line[vstart:i]
    return result
