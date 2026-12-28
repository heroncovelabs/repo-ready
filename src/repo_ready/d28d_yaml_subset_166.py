"""Parser for a small, deterministic subset of YAML (variant d28d-166).

Supported syntax:

- ``key: value`` pairs, one per line, where ``key`` matches
  ``[A-Za-z_][A-Za-z0-9_.-]*``;
- nested mappings introduced by ``key:`` with no value, followed by children
  indented by exactly two more spaces than the parent;
- scalar values: ``true``/``false``, ``null``/``~``, decimal integers without
  leading zeros, finite floats, double- or single-quoted strings, and bare
  strings;
- full-line and trailing ``#`` comments (outside quotes), blank lines.

Indentation must use spaces only.  Tabs, carriage returns, other control
characters, duplicate keys in one mapping, flow collections and anything else
outside the subset raise ``YamlSubsetError`` carrying the 1-based line number.
Parsing is pure: the same text always yields an equal ``ConfigDocument``, and
entries keep their order of appearance in the source.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "MAX_INTEGER_DIGITS",
    "ConfigDocument",
    "ConfigNode",
    "FlatEntry",
    "ScalarValue",
    "YamlSubsetError",
    "parse_config",
    "parse_scalar",
]

MAX_DEPTH = 16
"""Largest allowed nesting depth of mappings below the top level."""

MAX_INTEGER_DIGITS = 64
"""Largest allowed number of digits in an integer scalar."""

INDENT_STEP = 2

ScalarValue = Union[bool, int, float, str, None]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(
    r"[-+]?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)"
)
_FORBIDDEN_BARE_START = frozenset("[]{}|>&*!@`%,?")


class YamlSubsetError(ValueError):
    """Raised for any text outside the supported subset or for invalid arguments.

    ``line`` is the 1-based source line, or ``None`` when the problem is not
    tied to a line (for example in ``parse_scalar``).
    """

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        if line is None:
            super().__init__(message)
        else:
            super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class ConfigNode:
    """One ``key`` of a mapping.

    A scalar node has ``is_mapping`` false, ``value`` set and no ``children``.
    A mapping node has ``is_mapping`` true, ``value`` None and one or more
    ``children`` in source order.
    """

    key: str
    line: int
    is_mapping: bool
    value: ScalarValue = None
    children: tuple[ConfigNode, ...] = ()


@dataclass(frozen=True)
class FlatEntry:
    """A scalar leaf with its dotted path, value and source line."""

    path: str
    value: ScalarValue
    line: int


@dataclass(frozen=True)
class ConfigDocument:
    """Top-level entries of a parsed document, in source order."""

    entries: tuple[ConfigNode, ...] = field(default=())

    def flatten(self) -> tuple[FlatEntry, ...]:
        """Return every scalar leaf in source order with its dotted path."""
        out: list[FlatEntry] = []

        def walk(nodes: tuple[ConfigNode, ...], prefix: str) -> None:
            for node in nodes:
                path = f"{prefix}.{node.key}" if prefix else node.key
                if node.is_mapping:
                    walk(node.children, path)
                else:
                    out.append(FlatEntry(path, node.value, node.line))

        walk(self.entries, "")
        return tuple(out)


@dataclass(frozen=True)
class _Line:
    number: int
    indent: int
    key: str
    value: ScalarValue
    has_value: bool


def parse_config(text: str) -> ConfigDocument:
    """Parse ``text`` into a ``ConfigDocument``.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``YamlSubsetError``
    (a ``ValueError``) for any malformed content.  Empty text, or text holding
    only blank lines and comments, yields an empty document.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    lines: list[_Line] = []
    for number, raw_line in enumerate(text.split("\n"), start=1):
        parsed = _parse_line(raw_line, number)
        if parsed is not None:
            lines.append(parsed)

    nodes, position = _parse_block(lines, 0, 0, 0)
    if position != len(lines):  # pragma: no cover - guarded by _parse_block
        raise YamlSubsetError("unexpected content", lines[position].number)
    return ConfigDocument(entries=nodes)


def parse_scalar(raw: str) -> ScalarValue:
    """Parse one scalar token (as it would appear after ``key:``).

    Comments are not allowed here.  Raises ``TypeError`` for non-``str`` input
    and ``YamlSubsetError`` for an empty or malformed token.
    """
    if not isinstance(raw, str):
        raise TypeError(f"raw must be str, not {type(raw).__name__}")
    token = raw.strip(" ")
    if token[:1] in ("\"", "'"):
        value, end = _parse_quoted(token, None)
        if end != len(token):
            raise YamlSubsetError("unexpected text after quoted string")
        return value
    return _parse_scalar_token(token, None)


def _check_printable(raw: str, number: int) -> None:
    for char in raw:
        if char == "\t":
            raise YamlSubsetError("tab characters are not allowed", number)
        if unicodedata.category(char) == "Cc":
            raise YamlSubsetError("control characters are not allowed", number)


def _parse_line(raw: str, number: int) -> _Line | None:
    _check_printable(raw, number)
    content = raw.rstrip(" ")
    stripped = content.lstrip(" ")
    if stripped == "" or stripped.startswith("#"):
        return None

    indent = len(content) - len(stripped)
    if indent % INDENT_STEP != 0:
        raise YamlSubsetError("indentation must be a multiple of 2 spaces", number)

    match = _KEY_RE.match(stripped)
    if match is None:
        raise YamlSubsetError("expected a 'key: value' line", number)
    key = match.group(0)
    rest = stripped[len(key) :]
    if not rest.startswith(":"):
        raise YamlSubsetError("expected ':' after key", number)
    rest = rest[1:]
    if rest and not rest.startswith(" "):
        raise YamlSubsetError("expected a space after ':'", number)
    rest = rest.lstrip(" ")

    if rest == "" or rest.startswith("#"):
        return _Line(number, indent, key, None, False)
    return _Line(number, indent, key, _parse_value(rest, number), True)


def _parse_value(rest: str, number: int) -> ScalarValue:
    """Parse the text after ``key:`` (non-empty, no leading spaces)."""
    if rest[0] in "\"'":
        value, end = _parse_quoted(rest, number)
        tail = rest[end:].lstrip(" ")
        if tail and not tail.startswith("#"):
            raise YamlSubsetError("unexpected text after quoted string", number)
        return value

    comment = rest.find(" #")
    token = rest if comment < 0 else rest[:comment]
    return _parse_scalar_token(token.rstrip(" "), number)


def _parse_quoted(rest: str, number: int | None) -> tuple[str, int]:
    """Return ``(value, index_after_closing_quote)`` for a quoted string."""
    quote = rest[0]
    chars: list[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if quote == "'":
            if char == "'":
                if i + 1 < len(rest) and rest[i + 1] == "'":
                    chars.append("'")
                    i += 2
                    continue
                return "".join(chars), i + 1
            chars.append(char)
        else:
            if char == '"':
                return "".join(chars), i + 1
            if char == "\\":
                if i + 1 >= len(rest):
                    break
                escape = rest[i + 1]
                mapped = {"\\": "\\", '"': '"', "n": "\n", "t": "\t"}.get(escape)
                if mapped is None:
                    raise YamlSubsetError(f"unsupported escape '\\{escape}'", number)
                chars.append(mapped)
                i += 2
                continue
            chars.append(char)
        i += 1
    raise YamlSubsetError("unterminated quoted string", number)


def _parse_scalar_token(token: str, number: int | None) -> ScalarValue:
    if token == "":
        raise YamlSubsetError("empty value", number)
    if token in ("true", "false"):
        return token == "true"
    if token in ("null", "~"):
        return None
    if _INT_RE.fullmatch(token):
        digits = token.lstrip("+-")
        if len(digits) > MAX_INTEGER_DIGITS:
            raise YamlSubsetError("integer has too many digits", number)
        return int(token)
    if _FLOAT_RE.fullmatch(token):
        value = float(token)
        if not math.isfinite(value):
            raise YamlSubsetError("float is out of range", number)
        return value
    if token[0] in _FORBIDDEN_BARE_START:
        raise YamlSubsetError("unsupported syntax in value", number)
    if ": " in token or token.endswith(":"):
        raise YamlSubsetError("unexpected ':' in value", number)
    return token


def _parse_block(
    lines: list[_Line], position: int, indent: int, depth: int
) -> tuple[tuple[ConfigNode, ...], int]:
    """Parse sibling entries at ``indent`` starting at ``position``."""
    nodes: list[ConfigNode] = []
    seen: set[str] = set()
    while position < len(lines):
        line = lines[position]
        if line.indent < indent:
            break
        if line.indent > indent:
            raise YamlSubsetError("unexpected indentation", line.number)
        if line.key in seen:
            raise YamlSubsetError(f"duplicate key '{line.key}'", line.number)
        seen.add(line.key)

        nested = position + 1 < len(lines) and lines[position + 1].indent > indent
        if line.has_value:
            if nested:
                raise YamlSubsetError(
                    "unexpected indentation after value", lines[position + 1].number
                )
            nodes.append(ConfigNode(line.key, line.number, False, line.value))
            position += 1
        elif nested:
            child_indent = indent + INDENT_STEP
            if lines[position + 1].indent != child_indent:
                raise YamlSubsetError("unexpected indentation", lines[position + 1].number)
            if depth + 1 > MAX_DEPTH:
                raise YamlSubsetError("nesting is too deep", lines[position + 1].number)
            children, position = _parse_block(lines, position + 1, child_indent, depth + 1)
            nodes.append(ConfigNode(line.key, line.number, True, None, children))
        else:
            nodes.append(ConfigNode(line.key, line.number, False, None))
            position += 1
    return tuple(nodes), position
