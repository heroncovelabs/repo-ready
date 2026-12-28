"""Parse a small, deterministic YAML-like key-value config subset.

The accepted grammar is intentionally narrow:

* Each meaningful line is ``key: value`` or ``key:``.  A bare ``key:``
  opens a nested mapping when the following line is indented deeper;
  otherwise its value is ``None``.
* Keys match ``[A-Za-z_][A-Za-z0-9_.-]*`` and must be unique within their
  mapping.
* Indentation uses spaces only; a dedent must return to an enclosing level.
* Blank lines and lines whose first non-space character is ``#`` are ignored.
  Unquoted values may carry a trailing `` # comment``.
* Scalars are typed: ``null``/``~`` -> ``None``, ``true``/``false`` -> ``bool``,
  decimal integers -> ``int``, decimal floats -> ``float``, ``"..."`` and
  ``'...'`` -> ``str`` (with ``\\" \\\\ \\n \\t`` escapes in double quotes and
  ``''`` in single quotes), and anything else -> plain ``str``.
* Flow collections, sequences, anchors, tags and block scalars are rejected.

:func:`parse_entries` returns every leaf in document order with its 1-based
line number; :func:`parse` returns the equivalent nested ``dict``.  Malformed
input raises :class:`YamlSubsetError`, which carries the offending line.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Union

Scalar = Union[None, bool, int, float, str]

_KEY_LINE = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*):(?P<rest>.*)")
_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?=[eE]))(?:[eE][-+]?[0-9]+)?")
_INLINE_COMMENT = re.compile(r"\s#")
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`,?")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KEYWORDS: dict[str, Scalar] = {"null": None, "~": None, "true": True, "false": False}


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is the 1-based offending line."""

    def __init__(self, line: int, message: str) -> None:
        self.line = line
        self.message = message
        super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class Entry:
    """A leaf value, the key path leading to it and its source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int


@dataclass
class _Level:
    indent: int
    path: tuple[str, ...]
    keys: set[str]


def parse_entries(text: str) -> tuple[Entry, ...]:
    """Return every leaf of ``text`` in document order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")

    entries: list[Entry] = []
    levels = [_Level(indent=0, path=(), keys=set())]
    pending: tuple[tuple[str, ...], int] | None = None

    for number, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        stripped = raw.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        if stripped[0].isspace():
            raise YamlSubsetError(number, "indentation must use spaces only")
        indent = len(raw) - len(stripped)

        if pending is not None:
            pending_path, pending_line = pending
            pending = None
            if indent > levels[-1].indent:
                levels.append(_Level(indent=indent, path=pending_path, keys=set()))
            else:
                entries.append(Entry(pending_path, None, pending_line))
        elif indent > levels[-1].indent:
            raise YamlSubsetError(number, "unexpected indentation")

        while indent < levels[-1].indent:
            levels.pop()
        if indent != levels[-1].indent:
            raise YamlSubsetError(number, "dedent does not match any enclosing level")

        match = _KEY_LINE.fullmatch(stripped.rstrip())
        if match is None:
            raise YamlSubsetError(number, "expected 'key: value'")
        key, rest = match.group("key"), match.group("rest")
        level = levels[-1]
        if key in level.keys:
            raise YamlSubsetError(number, f"duplicate key {key!r}")
        level.keys.add(key)
        path = level.path + (key,)

        if rest and not rest[0].isspace():
            raise YamlSubsetError(number, "expected a space after ':'")
        value_text = rest.strip()
        if not value_text or value_text.startswith("#"):
            pending = (path, number)
        else:
            entries.append(Entry(path, _parse_scalar(value_text, number), number))

    if pending is not None:
        entries.append(Entry(pending[0], None, pending[1]))
    return tuple(entries)


def parse(text: str) -> dict[str, Any]:
    """Return ``text`` as nested dicts whose keys keep document order."""
    root: dict[str, Any] = {}
    for entry in parse_entries(text):
        node = root
        for key in entry.path[:-1]:
            node = node.setdefault(key, {})
        node[entry.path[-1]] = entry.value
    return root


def _parse_scalar(text: str, line: int) -> Scalar:
    if text[0] == '"':
        return _parse_quoted(text, line, _read_double)
    if text[0] == "'":
        return _parse_quoted(text, line, _read_single)
    if text[0] in _RESERVED_STARTS or text == "-" or text.startswith("- "):
        raise YamlSubsetError(line, f"unsupported syntax {text[0]!r}")

    comment = _INLINE_COMMENT.search(text)
    if comment is not None:
        text = text[: comment.start()].rstrip()
    if text in _KEYWORDS:
        return _KEYWORDS[text]
    if _INT.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def _parse_quoted(text: str, line: int, reader: Callable[[str, int], tuple[str, int]]) -> str:
    value, end = reader(text, line)
    trailing = text[end:].strip()
    if trailing and not (trailing.startswith("#") and text[end].isspace()):
        raise YamlSubsetError(line, "unexpected text after closing quote")
    return value


def _read_double(text: str, line: int) -> tuple[str, int]:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return "".join(chars), index + 1
        if char == "\\":
            escape = text[index + 1 : index + 2]
            if escape not in _DOUBLE_ESCAPES:
                raise YamlSubsetError(line, f"unknown escape sequence '\\{escape}'")
            chars.append(_DOUBLE_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(line, "unterminated double-quoted string")


def _read_single(text: str, line: int) -> tuple[str, int]:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            return "".join(chars), index + 1
        chars.append(char)
        index += 1
    raise YamlSubsetError(line, "unterminated single-quoted string")
