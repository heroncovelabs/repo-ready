"""Parse a mapping-only subset of YAML for configuration files.

Records use ``key: value`` or ``key:``. A key without a value opens a
mapping, which may be empty. Root keys are unindented; child keys use
spaces and must align with their siblings. Keys match
``[A-Za-z_][A-Za-z0-9_.-]*`` and cannot repeat within a mapping.

Scalars are plain or quoted strings, signed decimal integers, finite
decimal floats (including scientific notation), booleans, or null.
``true``, ``false``, and ``null`` are case-insensitive; ``~`` is also
null. A leading zero on a multi-digit integer part prevents numeric
conversion. Double quotes use JSON escapes and single quotes escape an
apostrophe by doubling it. A ``#`` at the start of a record or value,
or after a space outside quotes, starts a comment.

Only LF and CRLF line endings are supported. Literal ASCII control
characters, including tabs, are not allowed within a line. Sequences,
flow collections, anchors, tags, and multiline scalars are not supported.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TypeAlias

__all__ = ["KeyPath", "Scalar", "YamlDocument", "YamlSubsetError", "YamlValue", "parse_yaml_subset"]

Scalar: TypeAlias = str | int | float | bool | None
YamlValue: TypeAlias = Scalar | dict[str, "YamlValue"]
KeyPath: TypeAlias = tuple[str, ...]

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_INLINE_COMMENT = re.compile(r"(?<= )#")
_MAPPING_SEPARATOR = re.compile(r":(?: |$)")
_SINGLE_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_DECIMAL = r"(?:0|[1-9][0-9]*)"
_INTEGER = re.compile(rf"[+-]?{_DECIMAL}")
_FLOAT = re.compile(
    rf"[+-]?(?:(?:{_DECIMAL}\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    rf"|{_DECIMAL}[eE][+-]?[0-9]+)"
)
# Stay within Python's minimum configurable integer conversion limit.
_MAX_INTEGER_DIGITS = 640
_JSON_DECODER = json.JSONDecoder()

class YamlSubsetError(ValueError):
    """A syntax error with a one-based source line and a diagnostic message."""

    def __init__(self, line: int, message: str) -> None:
        self.line = line
        self.message = message
        super().__init__(f"line {line}: {message}")

@dataclass(frozen=True)
class YamlDocument:
    """Parsed data and key locations, both in source order.

    ``line_numbers`` includes every key, including mapping headers.
    Each tuple element is one literal key, so a dot in a key does not
    indicate nesting.
    """

    data: dict[str, YamlValue]
    line_numbers: dict[KeyPath, int]

@dataclass
class _Frame:
    indent: int
    path: KeyPath
    data: dict[str, YamlValue]

def _parse_quoted(value: str, line: int) -> str:
    if value.startswith('"'):
        try:
            decoded, end = _JSON_DECODER.raw_decode(value)
        except json.JSONDecodeError:
            raise YamlSubsetError(line, "invalid double-quoted string") from None
    else:
        match = _SINGLE_QUOTED.match(value)
        if match is None:
            raise YamlSubsetError(line, "unterminated single-quoted string")
        decoded = match[1].replace("''", "'")
        end = match.end()

    remainder = value[end:]
    tail = remainder.lstrip(" ")
    if tail and (not remainder.startswith(" ") or not tail.startswith("#")):
        raise YamlSubsetError(line, "unexpected text after quoted string")
    return decoded

def _parse_scalar(value: str, line: int) -> Scalar:
    if value.startswith(("'", '"')):
        return _parse_quoted(value, line)

    comment = _INLINE_COMMENT.search(value)
    if comment is not None:
        value = value[:comment.start()].rstrip(" ")

    if (
        value[0] in "[]{}&,*!|>@`%"
        or value in ("-", "?")
        or value.startswith(("- ", "? "))
        or _MAPPING_SEPARATOR.search(value)
    ):
        raise YamlSubsetError(line, "unsupported plain value; quote it to use it as text")

    lowered = value.lower()
    if lowered in ("null", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in (".inf", "+.inf", "-.inf", ".nan"):
        raise YamlSubsetError(line, "float must be finite")
    if _INTEGER.fullmatch(value):
        if len(value.lstrip("+-")) > _MAX_INTEGER_DIGITS:
            raise YamlSubsetError(line, f"integer exceeds {_MAX_INTEGER_DIGITS} digits")
        return int(value)
    if _FLOAT.fullmatch(value):
        number = float(value)
        if not math.isfinite(number):
            raise YamlSubsetError(line, "float must be finite")
        return number
    return value

def parse_yaml_subset(text: str) -> YamlDocument:
    """Parse configuration text, preserving key order and source line numbers.

    Empty or comment-only text yields an empty document. Non-string
    inputs raise ``TypeError``; malformed text raises ``YamlSubsetError``
    at the first invalid line. Decimal integers are limited to 640 digits
    (excluding the sign).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    data: dict[str, YamlValue] = {}
    line_numbers: dict[KeyPath, int] = {}
    stack = [_Frame(0, (), data)]
    pending: tuple[KeyPath, dict[str, YamlValue]] | None = None

    for line, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        if _CONTROL.search(raw):
            raise YamlSubsetError(line, "tabs and other ASCII control characters are not allowed")
        record = raw.strip(" ")
        if not record or record.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))

        if indent > stack[-1].indent:
            if pending is None:
                raise YamlSubsetError(line, "unexpected indentation; expected a mapping header")
            path, child = pending
            stack.append(_Frame(indent, path, child))
        elif indent < stack[-1].indent:
            while indent < stack[-1].indent:
                stack.pop()
            if indent != stack[-1].indent:
                raise YamlSubsetError(line, "indentation does not match an enclosing mapping")

        frame = stack[-1]
        key, separator, raw_value = record.partition(":")
        key = key.rstrip(" ")
        if not separator or not _KEY.fullmatch(key):
            raise YamlSubsetError(line, "expected a valid mapping key followed by ':'")
        if raw_value and not raw_value.startswith(" "):
            raise YamlSubsetError(line, "expected a space after ':'")
        if key in frame.data:
            raise YamlSubsetError(line, f"duplicate key {key!r}")

        path = (*frame.path, key)
        value = raw_value.lstrip(" ")
        if not value or value.startswith("#"):
            child = {}
            frame.data[key] = child
            pending = (path, child)
        else:
            frame.data[key] = _parse_scalar(value, line)
            pending = None
        line_numbers[path] = line

    return YamlDocument(data, line_numbers)
