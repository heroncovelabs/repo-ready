"""Parse a small, deterministic subset of YAML (variant d28d-026).

``parse_yaml_subset`` accepts block mappings only:

- ``key: value`` sets a scalar; ``key:`` opens a nested mapping, which must
  contain at least one entry indented exactly two more spaces;
- keys match ``[A-Za-z_][A-Za-z0-9_-]*`` and are unique within their mapping;
- blank lines are ignored; ``#`` starts a comment at the start of a line or
  after a space (outside quotes);
- lines end with LF or CRLF; other control characters, tabs included, are
  rejected everywhere.

Scalars are typed as follows:

- ``null``, ``true`` and ``false`` (lowercase only);
- integers such as ``-12`` and floats such as ``1.5`` or ``2e3``, without a
  leading ``+`` or leading zeros, at most ``MAX_NUMBER_LENGTH`` characters,
  and within float range;
- double-quoted strings with the escapes ``\\\\``, ``\\"``, ``\\n``, ``\\r`` and
  ``\\t``, and single-quoted strings where ``''`` is a literal quote;
- plain strings: printable text starting with a letter, ``_`` or ``/`` that
  contains no ``": "`` and does not end with ``:``.  Ambiguous words such as
  ``True``, ``NULL``, ``yes`` or ``off`` must be quoted.

Everything else raises ``YamlSubsetError`` with the 1-based line number.
Entries keep their source order, and empty input gives an empty document.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

MAX_DEPTH = 32
MAX_NUMBER_LENGTH = 100

Scalar = str | int | float | bool | None

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)")
_DOUBLE_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
_SINGLE_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
_LITERALS: dict[str, bool | None] = {"null": None, "true": True, "false": False}
_AMBIGUOUS = frozenset({*_LITERALS, "yes", "no", "on", "off", "y", "n"})


class YamlSubsetError(ValueError):
    """A syntax error; ``line`` is 1-based and ``reason`` omits the line."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class Entry:
    """One key with the line it was declared on.

    ``value`` is a scalar, or a tuple of child entries for a nested mapping.
    """

    key: str
    value: Scalar | tuple[Entry, ...]
    line: int


@dataclass(frozen=True)
class Document:
    """The top-level entries of a parsed document, in source order."""

    entries: tuple[Entry, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return the document as new nested dictionaries in source order."""
        return _to_dict(self.entries)


def _to_dict(entries: tuple[Entry, ...]) -> dict[str, object]:
    return {e.key: _to_dict(e.value) if isinstance(e.value, tuple) else e.value for e in entries}


@dataclass(frozen=True)
class _Line:
    number: int
    depth: int
    key: str
    rest: str


def parse_yaml_subset(text: str) -> Document:
    """Parse ``text`` into a ``Document``.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``YamlSubsetError``
    for any input outside the supported subset.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines = _scan(text)
    entries, _ = _build(lines, 0, 0)
    return Document(entries)


def _scan(text: str) -> list[_Line]:
    lines: list[_Line] = []
    pieces = text.split("\n")
    for number, raw in enumerate(pieces, start=1):
        # A carriage return is only part of a line ending when an LF follows it.
        if number < len(pieces):
            raw = raw.removesuffix("\r")
        if any(unicodedata.category(c) in ("Cc", "Cs", "Zl", "Zp") for c in raw):
            raise YamlSubsetError(number, "control character (tabs are not allowed)")
        body = raw.lstrip(" ")
        if not body or body.startswith("#"):
            continue
        indent = len(raw) - len(body)
        if indent % 2:
            raise YamlSubsetError(number, "indentation must be a multiple of two spaces")
        depth = indent // 2
        if depth >= MAX_DEPTH:
            raise YamlSubsetError(number, f"nesting deeper than {MAX_DEPTH} levels")
        key, colon, rest = body.partition(":")
        if not colon:
            raise YamlSubsetError(number, "expected 'key: value' or 'key:'")
        if not _KEY.fullmatch(key):
            raise YamlSubsetError(number, "invalid key")
        if rest and not rest.startswith(" "):
            raise YamlSubsetError(number, "expected a space after ':'")
        lines.append(_Line(number, depth, key, rest.strip(" ")))
    return lines


def _build(lines: list[_Line], start: int, depth: int) -> tuple[tuple[Entry, ...], int]:
    """Collect the mapping at ``depth``; return it and the next unused index."""
    entries: list[Entry] = []
    seen: set[str] = set()
    index = start
    while index < len(lines) and lines[index].depth >= depth:
        line = lines[index]
        if line.depth > depth:
            raise YamlSubsetError(line.number, "unexpected indentation")
        if line.key in seen:
            raise YamlSubsetError(line.number, f"duplicate key '{line.key}'")
        seen.add(line.key)
        index += 1
        value: Scalar | tuple[Entry, ...]
        if line.rest and not line.rest.startswith("#"):
            value = _scalar(line.rest, line.number)
        else:
            value, index = _build(lines, index, depth + 1)
            if not value:
                raise YamlSubsetError(line.number, f"key '{line.key}' has no value or nested entries")
        entries.append(Entry(line.key, value, line.number))
    return tuple(entries), index


def _scalar(source: str, line: int) -> Scalar:
    """Type a non-empty value that has no surrounding spaces."""
    if source[0] in "\"'":
        return _quoted(source, line)
    token = source.partition(" #")[0].rstrip(" ")
    if token in _LITERALS:
        return _LITERALS[token]
    if _INTEGER.fullmatch(token) or _FLOAT.fullmatch(token):
        return _number(token, line)
    if token.lower() in _AMBIGUOUS:
        raise YamlSubsetError(line, "ambiguous word must be quoted")
    if not (
        (token[0].isalpha() or token[0] in "_/")
        and token.isprintable()
        and ": " not in token
        and not token.endswith(":")
    ):
        raise YamlSubsetError(line, "unsupported or malformed value")
    return token


def _number(token: str, line: int) -> int | float:
    if len(token) > MAX_NUMBER_LENGTH:
        raise YamlSubsetError(line, f"number longer than {MAX_NUMBER_LENGTH} characters")
    if _INTEGER.fullmatch(token):
        return int(token)
    number = float(token)
    underflow = number == 0 and any(c in "123456789" for c in re.split("[eE]", token)[0])
    if not math.isfinite(number) or underflow:
        raise YamlSubsetError(line, "number out of float range")
    return number


def _quoted(source: str, line: int) -> str:
    double = source[0] == '"'
    match = (_DOUBLE_QUOTED if double else _SINGLE_QUOTED).match(source)
    if match is None:
        raise YamlSubsetError(line, "unterminated quoted string")
    tail = source[match.end() :]
    if tail and not (tail.startswith(" ") and tail.lstrip(" ").startswith("#")):
        raise YamlSubsetError(line, "unexpected text after quoted string")
    body = match.group(1)
    if not double:
        return body.replace("''", "'")

    def unescape(escape: re.Match[str]) -> str:
        if escape.group(1) not in _ESCAPES:
            raise YamlSubsetError(line, "unsupported escape sequence")
        return _ESCAPES[escape.group(1)]

    return re.sub(r"\\(.)", unescape, body)
