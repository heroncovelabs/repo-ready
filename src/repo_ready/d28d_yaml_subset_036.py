"""Deterministic parser for a small, strict YAML-like key-value subset.

Supported syntax, one construct per line:

* ``key: value`` assigns a scalar; ``key:`` followed by a more deeply indented
  block opens a nested mapping, otherwise it assigns ``None``.
* Keys match ``[A-Za-z_][A-Za-z0-9_.-]*`` and must be unique per mapping.
* Indentation uses spaces only and must be consistent within a block.
* Blank lines and lines whose first non-space character is ``#`` are ignored;
  `` #`` after a value starts a trailing comment.
* Scalars: ``null``/``~``, ``true``/``false``, decimal integers, decimal
  floats (optional exponent), double-quoted strings with ``\\" \\\\ \\n \\t``
  escapes, single-quoted strings with ``''`` escapes, and plain strings.

Anything else (sequences, flow collections, anchors, tags, block scalars,
tabs) raises :class:`YamlSubsetError` carrying the 1-based line number.
Mappings preserve document order, so output is fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

Scalar = Union[None, bool, int, float, str]
Mapping = dict[str, "Value"]
Value = Union[Scalar, Mapping]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][-+]?[0-9]+)?")
_RESERVED_START = frozenset("[]{}&*!|>%@`?,")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is the 1-based source line."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class Entry:
    """A scalar leaf: its key path from the root, value and source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class Document:
    """Parsed result: the nested mapping plus leaf entries in source order."""

    data: Mapping
    entries: tuple[Entry, ...]


@dataclass
class _Frame:
    indent: int
    mapping: Mapping
    path: tuple[str, ...]


@dataclass
class _Pending:
    """A ``key:`` line whose meaning depends on the next content line."""

    frame: _Frame
    key: str
    line: int


def parse_scalar(raw: str, line: int = 1) -> Scalar:
    """Convert one scalar token, with optional trailing comment, to a Python value."""
    if not isinstance(raw, str):
        raise TypeError("raw must be a str")
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise ValueError("line must be a positive int")
    text = raw.strip()
    if text.startswith('"'):
        return _parse_double(text, line)
    if text.startswith("'"):
        return _parse_single(text, line)
    text = _strip_comment(text)
    if not text:
        return None
    if text[0] in _RESERVED_START or text == "-" or text.startswith("- "):
        raise YamlSubsetError(line, f"unsupported value syntax {text[0]!r}")
    if text in ("null", "~"):
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    return text


def parse_document(text: str) -> Document:
    """Parse ``text`` into a :class:`Document`."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    root: Mapping = {}
    stack = [_Frame(0, root, ())]
    entries: list[Entry] = []
    pending: _Pending | None = None

    for number, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        content = line.lstrip(" ")
        if content.startswith("\t"):
            raise YamlSubsetError(number, "tabs are not allowed for indentation")
        if not content.strip() or content.startswith("#"):
            continue
        indent = len(line) - len(content)

        if pending is not None:
            if indent > pending.frame.indent:
                child: Mapping = {}
                pending.frame.mapping[pending.key] = child
                stack.append(_Frame(indent, child, pending.frame.path + (pending.key,)))
            else:
                _assign(pending.frame, pending.key, None, pending.line, entries)
            pending = None

        while indent < stack[-1].indent:
            stack.pop()
        if indent != stack[-1].indent:
            raise YamlSubsetError(number, "inconsistent indentation")

        key, rest = _split_key(content.rstrip(), number)
        frame = stack[-1]
        if key in frame.mapping:
            raise YamlSubsetError(number, f"duplicate key {key!r}")
        if not _strip_comment(rest.strip()):
            pending = _Pending(frame, key, number)
        else:
            _assign(frame, key, parse_scalar(rest, number), number, entries)

    if pending is not None:
        _assign(pending.frame, pending.key, None, pending.line, entries)
    return Document(root, tuple(entries))


def parse(text: str) -> Mapping:
    """Parse ``text`` and return the nested mapping."""
    return parse_document(text).data


def flatten(text: str) -> dict[str, Scalar]:
    """Parse ``text`` and return ``{dotted.key: value}`` in source order."""
    return {entry.dotted_key: entry.value for entry in parse_document(text).entries}


def _assign(frame: _Frame, key: str, value: Scalar, line: int, entries: list[Entry]) -> None:
    frame.mapping[key] = value
    entries.append(Entry(frame.path + (key,), value, line))


def _split_key(content: str, line: int) -> tuple[str, str]:
    if content.startswith("- ") or content == "-":
        raise YamlSubsetError(line, "sequences are not supported")
    match = _KEY_RE.match(content)
    if match is None:
        raise YamlSubsetError(line, "expected a key")
    key = match.group()
    rest = content[match.end():]
    if not rest.startswith(":"):
        raise YamlSubsetError(line, f"expected ':' after key {key!r}")
    rest = rest[1:]
    if rest and not rest.startswith(" "):
        raise YamlSubsetError(line, "expected a space after ':'")
    return key, rest


def _strip_comment(text: str) -> str:
    if text.startswith("#"):
        return ""
    index = text.find(" #")
    return (text if index < 0 else text[:index]).rstrip()


def _check_trailer(trailer: str, line: int) -> None:
    if _strip_comment(trailer.strip()):
        raise YamlSubsetError(line, "unexpected text after quoted string")


def _parse_double(text: str, line: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            _check_trailer(text[index + 1:], line)
            return "".join(chars)
        if char == "\\":
            escape = text[index + 1:index + 2]
            if escape not in _DOUBLE_ESCAPES:
                raise YamlSubsetError(line, f"invalid escape '\\{escape}'")
            chars.append(_DOUBLE_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(line, "unterminated double-quoted string")


def _parse_single(text: str, line: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1:index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_trailer(text[index + 1:], line)
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(line, "unterminated single-quoted string")
