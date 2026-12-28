"""Parse a small, deterministic YAML-like key/value config subset.

Supported syntax (variant d28d-046):

- ``key: value`` pairs, one per line;
- ``key:`` with nothing after it, followed by a more deeply indented block,
  opens a nested mapping; with no indented block the value is ``None``;
- indentation with spaces only; a block's lines share one indentation and a
  dedent must return to an enclosing block's indentation;
- blank lines and ``#`` comments (whole-line, or after a value preceded by
  whitespace);
- typed scalars: ``null``/``~``/empty -> ``None``, ``true``/``false`` ->
  ``bool``, decimal integers -> ``int``, decimal floats -> ``float``,
  ``"double"`` (with ``\\\\ \\" \\n \\t \\r`` escapes) and ``'single'``
  (with ``''`` for a quote) strings, and anything else as a plain string.

Keys match ``[A-Za-z0-9_][A-Za-z0-9_.-]*`` and must be unique within their
mapping.  Sequences, flow collections, anchors, tags, and block scalars are
rejected.  Mappings keep source order and ``entries`` lists every leaf in
source order with its 1-based line number, so equal inputs always produce equal
results.  Any syntax problem raises ``YamlSubsetError`` naming the line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

Scalar = Union[None, bool, int, float, str]
Value = Union[Scalar, dict[str, "Value"]]

_KEY_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\Z")
_FLOAT_RE = re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?=[eE]))(?:[eE][-+]?[0-9]+)?\Z")
_NULLS = frozenset({"null", "Null", "NULL", "~"})
_TRUES = frozenset({"true", "True", "TRUE"})
_FALSES = frozenset({"false", "False", "FALSE"})
_UNSUPPORTED_STARTS = frozenset("[]{}&*!|>%@`")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}


class YamlSubsetError(ValueError):
    """Raised for malformed input; ``line`` is the 1-based offending line."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """One leaf value, its key path from the root, and its source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int


@dataclass(frozen=True)
class ConfigDocument:
    """The parsed nested mapping plus every leaf entry in source order."""

    data: dict[str, Value]
    entries: tuple[ConfigEntry, ...]


@dataclass
class _Block:
    indent: int
    mapping: dict[str, Value]
    path: tuple[str, ...]


@dataclass
class _OpenKey:
    """A ``key:`` line whose value depends on whether an indented block follows."""

    block: _Block
    key: str
    line: int


def parse_config(text: str) -> ConfigDocument:
    """Parse ``text`` into a ``ConfigDocument``; raise ``YamlSubsetError`` on bad syntax."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    root = _Block(indent=0, mapping={}, path=())
    stack = [root]
    entries: list[ConfigEntry] = []
    open_key: _OpenKey | None = None

    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        body = line.lstrip(" ")
        if not body.strip() or body.startswith("#"):
            continue
        if body[0] == "\t":
            raise YamlSubsetError(number, "indentation must use spaces only")
        indent = len(line) - len(body)

        if open_key is not None:
            if indent > open_key.block.indent:
                child = _Block(indent, {}, open_key.block.path + (open_key.key,))
                open_key.block.mapping[open_key.key] = child.mapping
                stack.append(child)
            else:
                entries.append(_close_as_null(open_key))
            open_key = None

        if indent > stack[-1].indent:
            raise YamlSubsetError(number, "unexpected indentation")
        while indent < stack[-1].indent:
            stack.pop()
        block = stack[-1]
        if indent != block.indent:
            raise YamlSubsetError(number, "dedent does not match any enclosing block")

        key, rest = _split_pair(body, number)
        if key in block.mapping:
            raise YamlSubsetError(number, f"duplicate key {key!r}")
        if _strip_comment(rest) == "":
            block.mapping[key] = None
            open_key = _OpenKey(block, key, number)
            continue
        value = _parse_scalar(rest, number)
        block.mapping[key] = value
        entries.append(ConfigEntry(block.path + (key,), value, number))

    if open_key is not None:
        entries.append(_close_as_null(open_key))
    return ConfigDocument(data=root.mapping, entries=tuple(entries))


def loads(text: str) -> dict[str, Value]:
    """Parse ``text`` and return only the nested mapping."""
    return parse_config(text).data


def _close_as_null(open_key: _OpenKey) -> ConfigEntry:
    return ConfigEntry(open_key.block.path + (open_key.key,), None, open_key.line)


def _split_pair(body: str, number: int) -> tuple[str, str]:
    """Split ``key: rest`` (indentation already removed) into its two parts."""
    if body.startswith("- ") or body == "-":
        raise YamlSubsetError(number, "sequences are not supported")
    key, colon, rest = body.partition(":")
    if not colon:
        raise YamlSubsetError(number, "expected 'key: value'")
    key = key.rstrip(" ")
    if not key:
        raise YamlSubsetError(number, "empty key")
    if not _KEY_RE.match(key):
        raise YamlSubsetError(number, f"invalid key {key!r}")
    if rest and rest[0] != " ":
        raise YamlSubsetError(number, "expected a space after ':'")
    return key, rest.strip(" ")


def _strip_comment(rest: str) -> str:
    """Drop a trailing ``#`` comment from an unquoted value."""
    if rest.startswith("#"):
        return ""
    index = rest.find(" #")
    return (rest if index < 0 else rest[:index]).rstrip(" ")


def _parse_scalar(rest: str, number: int) -> Scalar:
    if rest[0] == '"':
        value, tail = _parse_double_quoted(rest, number)
    elif rest[0] == "'":
        value, tail = _parse_single_quoted(rest, number)
    else:
        return _parse_plain(_strip_comment(rest), number)
    comment = tail.lstrip(" ")
    if comment and (not comment.startswith("#") or comment == tail):
        raise YamlSubsetError(number, "unexpected text after closing quote")
    return value


def _parse_double_quoted(rest: str, number: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        if char == "\\":
            escape = rest[index + 1 : index + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(number, f"unsupported escape '\\{escape}'")
            chars.append(_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated double-quoted string")


def _parse_single_quoted(rest: str, number: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "'":
            if rest[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated single-quoted string")


def _parse_plain(token: str, number: int) -> Scalar:
    if token[0] in _UNSUPPORTED_STARTS:
        raise YamlSubsetError(number, f"unsupported value syntax {token[0]!r}")
    if token in _NULLS:
        return None
    if token in _TRUES:
        return True
    if token in _FALSES:
        return False
    if _INT_RE.match(token):
        return int(token)
    if _FLOAT_RE.match(token):
        return float(token)
    return token
