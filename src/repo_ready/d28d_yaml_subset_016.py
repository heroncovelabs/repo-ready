"""Parse a small, deterministic subset of YAML used for key-value config.

Supported syntax (variant d28d-016):

* ``key: value`` pairs, one per line.  Keys match ``[A-Za-z_][A-Za-z0-9_.-]*``.
* ``key:`` with nothing after it opens a nested mapping whose lines are
  indented by exactly two more spaces.  If no indented lines follow, the
  key's value is ``None``.
* Blank lines and lines whose first non-space character is ``#`` are ignored;
  `` #`` after a value starts an inline comment.
* Scalars are typed: ``null``/``~`` -> ``None``, ``true``/``false`` -> ``bool``,
  decimal integers (no leading zeros) -> ``int``, decimals such as ``1.5`` or
  ``-2.0e3`` -> ``float``.  Double-quoted strings support the escapes
  ``\\"``, ``\\\\``, ``\\n`` and ``\\t``; single-quoted strings use ``''`` for a
  literal quote.  Anything else is a plain string.

Lists, flow collections, anchors, tags and block scalars are rejected with a
:class:`YamlSubsetError` naming the offending 1-based line.  Mappings keep
source order, so output is fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Union

Scalar = Union[None, bool, int, float, str]

_INDENT_STEP = 2
_KEY_LINE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.-]*):(?:[ ](.*))?")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][-+]?[0-9]+)?")
_RESERVED_START = frozenset("[]{}&*!|>%@`,-?")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_CONSTANTS: dict[str, Scalar] = {"null": None, "~": None, "true": True, "false": False}


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is the 1-based source line."""

    def __init__(self, line: int, message: str) -> None:
        self.line = line
        self.message = message
        super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class Entry:
    """A leaf value, its key path from the document root, and its source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class ParsedConfig:
    """Result of :func:`parse`: nested ``data`` plus leaf ``entries`` in source order."""

    data: dict[str, Any]
    entries: tuple[Entry, ...]


def parse(text: str) -> ParsedConfig:
    """Parse ``text`` into nested dictionaries and line-numbered leaf entries."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")

    root: dict[str, Any] = {}
    # Each frame is (mapping, key path of that mapping); depth == index.
    stack: list[tuple[dict[str, Any], tuple[str, ...]]] = [(root, ())]
    entries: list[Entry] = []
    pending: tuple[str, int] | None = None  # key awaiting a nested block, its line

    def close_pending(key: str, key_line: int) -> None:
        # The key was already reserved as ``None``; record it as a leaf.
        entries.append(Entry(stack[-1][1] + (key,), None, key_line))

    for number, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        stripped = raw.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        _check_characters(raw, number)
        indent = len(raw) - len(stripped)
        if stripped[0] == "\t":
            raise YamlSubsetError(number, "tabs are not allowed in indentation")
        if indent % _INDENT_STEP:
            raise YamlSubsetError(number, f"indentation must be a multiple of {_INDENT_STEP} spaces")
        depth = indent // _INDENT_STEP

        if pending is not None:
            if depth == len(stack):
                mapping, path = stack[-1]
                key = pending[0]
                child: dict[str, Any] = {}
                mapping[key] = child
                stack.append((child, path + (key,)))
            else:
                close_pending(*pending)
            pending = None
        if depth >= len(stack):
            raise YamlSubsetError(number, "unexpected indentation")
        del stack[depth + 1 :]

        match = _KEY_LINE_RE.fullmatch(stripped.rstrip(" "))
        if match is None:
            raise YamlSubsetError(number, "expected 'key: value' or 'key:'")
        key, rest = match.group(1), match.group(2)
        mapping, path = stack[-1]
        if key in mapping:
            raise YamlSubsetError(number, f"duplicate key {'.'.join(path + (key,))!r}")

        value_text = _strip_comment(rest or "")
        if not value_text:
            mapping[key] = None  # reserve source order; replaced if a block follows
            pending = (key, number)
            continue
        value = _parse_scalar(value_text, number)
        mapping[key] = value
        entries.append(Entry(path + (key,), value, number))

    if pending is not None:
        close_pending(*pending)
    return ParsedConfig(root, tuple(entries))


def loads(text: str) -> dict[str, Any]:
    """Parse ``text`` and return only the nested mapping."""
    return parse(text).data


def _check_characters(raw: str, number: int) -> None:
    for char in raw:
        if char != "\t" and (ord(char) < 0x20 or ord(char) == 0x7F):
            raise YamlSubsetError(number, f"control character {char!r} is not allowed")


def _strip_comment(value: str) -> str:
    """Drop an unquoted trailing `` #`` comment and surrounding spaces."""
    value = value.strip(" \t")
    if value.startswith("#"):
        return ""
    if value[:1] in ('"', "'"):
        return value
    match = re.search(r"[ \t]#", value)
    return value[: match.start()].rstrip(" \t") if match else value


def _parse_scalar(text: str, number: int) -> Scalar:
    if text[0] == '"':
        return _parse_double_quoted(text, number)
    if text[0] == "'":
        return _parse_single_quoted(text, number)
    if text in _CONSTANTS:
        return _CONSTANTS[text]
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    if text[0] in _RESERVED_START:
        raise YamlSubsetError(number, f"unsupported syntax starting with {text[0]!r}")
    return text


def _parse_double_quoted(text: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            _check_after_quote(text[index + 1 :], number)
            return "".join(chars)
        if char == "\\":
            escape = text[index + 1 : index + 2]
            if escape not in _DOUBLE_ESCAPES:
                raise YamlSubsetError(number, f"invalid escape sequence '\\{escape}'")
            chars.append(_DOUBLE_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated double-quoted string")


def _parse_single_quoted(text: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_after_quote(text[index + 1 :], number)
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated single-quoted string")


def _check_after_quote(rest: str, number: int) -> None:
    if rest.strip(" \t") and not re.match(r"[ \t]+#", rest):
        raise YamlSubsetError(number, "unexpected text after closing quote")
