"""Deterministic parser for a small, strict subset of YAML (variant d28d-096).

The accepted subset is a block mapping of ``key: value`` lines:

- keys match ``[A-Za-z_][A-Za-z0-9_-]*`` and must be unique within a mapping;
- ``key:`` with nothing after it opens a nested mapping when the next
  significant line is indented deeper, and is ``None`` otherwise;
- indentation uses spaces only; children of a mapping share one indent and a
  dedent must return to an enclosing level;
- blank lines and ``#`` comments (whole-line, or after whitespace following a
  value) are ignored;
- scalars resolve to ``None`` (``null``, ``~``), ``bool`` (``true``,
  ``false``), ``int`` (``-12``), ``float`` (``1.5``, ``2.0e-3``) or ``str``.
  Strings may be plain, ``'single'`` (``''`` escapes a quote) or ``"double"``
  quoted (escapes ``\\"``, ``\\\\``, ``\\n``, ``\\t``).

Sequences, flow collections, anchors, tags and block scalars are rejected with
a :class:`YamlSubsetError` that carries the 1-based line number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Union

Scalar = Union[None, bool, int, float, str]

DEFAULT_MAX_DEPTH = 32

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_-]*):(?P<rest>.*)$")
_INT_RE = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][-+]?[0-9]+)?$")
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`,")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is the 1-based offending line."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class Entry:
    """A leaf value with its key path from the root and its source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        """Return the key path joined with ``.``."""
        return ".".join(self.path)


@dataclass(frozen=True)
class Document:
    """Result of :func:`parse_document`.

    ``data`` is the nested mapping in source order; ``entries`` lists every
    leaf value in source order.
    """

    data: dict[str, Any]
    entries: tuple[Entry, ...]


@dataclass(frozen=True)
class _Line:
    number: int
    indent: int
    key: str
    value: Scalar
    opens_block: bool


@dataclass
class _Level:
    indent: int
    mapping: dict[str, Any]
    path: tuple[str, ...]


def parse_document(text: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> Document:
    """Parse ``text`` into a :class:`Document`.

    ``max_depth`` bounds the number of key levels in any path (top-level keys
    are depth 1).  Raises :class:`TypeError` for a non-string ``text``, :class:`ValueError`
    for an invalid ``max_depth`` and :class:`YamlSubsetError` for syntax
    errors.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError(f"max_depth must be a positive int, got {max_depth!r}")

    root: dict[str, Any] = {}
    stack = [_Level(0, root, ())]
    entries: list[Entry] = []
    pending: _Line | None = None

    for line in _tokenize(text):
        if pending is not None:
            if line.indent > stack[-1].indent:
                if len(stack) >= max_depth:
                    raise YamlSubsetError(line.number, f"nesting deeper than max_depth={max_depth}")
                child: dict[str, Any] = {}
                stack[-1].mapping[pending.key] = child
                stack.append(_Level(line.indent, child, stack[-1].path + (pending.key,)))
            else:
                _store(stack[-1], pending, entries)
            pending = None
        elif line.indent > stack[-1].indent:
            raise YamlSubsetError(line.number, "unexpected indentation")

        while line.indent < stack[-1].indent:
            stack.pop()
        if line.indent != stack[-1].indent:
            raise YamlSubsetError(line.number, "dedent does not match any enclosing level")
        if line.key in stack[-1].mapping:
            raise YamlSubsetError(line.number, f"duplicate key {line.key!r}")

        if line.opens_block:
            stack[-1].mapping[line.key] = None
            pending = line
        else:
            _store(stack[-1], line, entries)

    if pending is not None:
        _store(stack[-1], pending, entries)
    return Document(data=root, entries=tuple(entries))


def parse(text: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> dict[str, Any]:
    """Parse ``text`` and return the nested mapping (see :func:`parse_document`)."""
    return parse_document(text, max_depth=max_depth).data


def _store(level: _Level, line: _Line, entries: list[Entry]) -> None:
    level.mapping[line.key] = line.value
    entries.append(Entry(level.path + (line.key,), line.value, line.number))


def _tokenize(text: str) -> list[_Line]:
    lines: list[_Line] = []
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for number, raw in enumerate(raw_lines, start=1):
        if number == 1 and raw.startswith(_BOM):
            raw = raw[len(_BOM) :]
        content = raw.lstrip(" ")
        indent = len(raw) - len(content)
        stripped = content.rstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if content.startswith("\t"):
            raise YamlSubsetError(number, "tabs are not allowed in indentation")
        if stripped == "-" or stripped.startswith("- "):
            raise YamlSubsetError(number, "sequences are not supported")
        match = _LINE_RE.match(stripped)
        if match is None:
            raise YamlSubsetError(number, "expected 'key: value'")
        rest = match.group("rest")
        if rest and not rest[0].isspace():
            raise YamlSubsetError(number, "expected a space after ':'")
        value, opens_block = _parse_value(rest.strip(), number)
        lines.append(_Line(number, indent, match.group("key"), value, opens_block))
    return lines


def _parse_value(raw: str, number: int) -> tuple[Scalar, bool]:
    """Return the scalar for ``raw`` and whether the line opens a block."""
    if raw.startswith('"'):
        return _parse_double_quoted(raw, number), False
    if raw.startswith("'"):
        return _parse_single_quoted(raw, number), False
    plain = _strip_comment(raw)
    if not plain:
        return None, True
    if plain[0] in _RESERVED_STARTS:
        raise YamlSubsetError(number, f"unsupported syntax starting with {plain[0]!r}")
    if plain == "-" or plain.startswith("- "):
        raise YamlSubsetError(number, "sequences are not supported")
    if ": " in plain or plain.endswith(":"):
        raise YamlSubsetError(number, "nested mapping values must be on their own line")
    return _resolve_plain(plain), False


def _resolve_plain(plain: str) -> Scalar:
    if plain in ("null", "~"):
        return None
    if plain == "true":
        return True
    if plain == "false":
        return False
    if _INT_RE.match(plain):
        return int(plain)
    if _FLOAT_RE.match(plain):
        return float(plain)
    return plain


def _strip_comment(raw: str) -> str:
    match = re.search(r"(?:^|\s)#", raw)
    return raw[: match.start()].rstrip() if match else raw


def _check_trailer(trailer: str, number: int) -> None:
    if trailer.strip() and not re.match(r"^\s+#", trailer):
        raise YamlSubsetError(number, "unexpected text after closing quote")


def _parse_double_quoted(raw: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(raw):
        char = raw[index]
        if char == '"':
            _check_trailer(raw[index + 1 :], number)
            return "".join(chars)
        if char == "\\":
            escape = raw[index + 1 : index + 2]
            if escape not in _DOUBLE_ESCAPES:
                raise YamlSubsetError(number, f"invalid escape sequence '\\{escape}'")
            chars.append(_DOUBLE_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated double-quoted string")


def _parse_single_quoted(raw: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(raw):
        char = raw[index]
        if char == "'":
            if raw[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_trailer(raw[index + 1 :], number)
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated single-quoted string")
