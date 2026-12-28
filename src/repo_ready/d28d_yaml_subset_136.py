"""Parse a small, deterministic YAML-like key/value config subset (variant d28d-136).

Supported syntax:

* ``key: value`` pairs, one per line;
* ``key:`` with a more deeply indented block opens a nested mapping
  (``key:`` with no block yields ``None``);
* indentation with spaces only, two spaces per nesting level;
* full-line comments (``# ...``) and inline comments after a space (``value  # note``);
* typed scalars: ``null``/``~``, ``true``/``false``, integers, floats,
  single- or double-quoted strings and plain strings.

Anything else (tabs, odd indentation, duplicate keys, missing colons,
unterminated quotes, ...) raises :class:`YamlSubsetError` carrying the
1-based line number. Mappings preserve source order, so output is
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Union

__all__ = [
    "INDENT_WIDTH",
    "Entry",
    "ParseResult",
    "Scalar",
    "YamlSubsetError",
    "loads",
    "parse",
    "parse_scalar",
]

INDENT_WIDTH = 2
_BOM = chr(0xFEFF)

Scalar = Union[None, bool, int, float, str]
Value = Union[Scalar, dict[str, "Value"]]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
# A float needs a decimal point or an exponent, so "007" stays a string.
_FLOAT_RE = re.compile(
    r"[-+]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+)"
)
_NULLS = frozenset({"null", "~"})
_BOOLS = {"true": True, "false": False}
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r", "0": "\0"}


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is 1-based (0 when not line-specific)."""

    def __init__(self, message: str, line: int = 0) -> None:
        self.message = message
        self.line = line
        super().__init__(f"line {line}: {message}" if line else message)


@dataclass(frozen=True)
class Entry:
    """A single ``key: value`` line; ``path`` is the full dotted key path as a tuple."""

    path: tuple[str, ...]
    value: Scalar
    line: int
    is_mapping: bool = False

    @property
    def key(self) -> str:
        return self.path[-1]

    @property
    def dotted(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class ParseResult:
    """Parsed document: nested ``data`` plus every entry in source order."""

    data: dict[str, Value]
    entries: tuple[Entry, ...]

    def get(self, dotted: str) -> Value:
        """Return the value at a dotted path such as ``"server.port"``; raise ``KeyError`` if absent."""
        if not isinstance(dotted, str) or not dotted:
            raise KeyError(dotted)
        node: Value = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(dotted)
            node = node[part]
        return node


def _strip_inline_comment(text: str) -> str:
    """Drop a trailing `` # comment`` from an unquoted value."""
    if text.startswith("#"):
        return ""
    match = re.search(r"\s#", text)
    return text[: match.start()] if match else text


def _parse_double_quoted(raw: str, line: int) -> tuple[str, str]:
    chars: list[str] = []
    i = 1
    while i < len(raw):
        ch = raw[i]
        if ch == "\\":
            if i + 1 >= len(raw):
                break
            escape = raw[i + 1]
            if escape not in _DOUBLE_ESCAPES:
                raise YamlSubsetError(f"unknown escape sequence '\\{escape}'", line)
            chars.append(_DOUBLE_ESCAPES[escape])
            i += 2
            continue
        if ch == '"':
            return "".join(chars), raw[i + 1 :]
        chars.append(ch)
        i += 1
    raise YamlSubsetError("unterminated double-quoted string", line)


def _parse_single_quoted(raw: str, line: int) -> tuple[str, str]:
    chars: list[str] = []
    i = 1
    while i < len(raw):
        ch = raw[i]
        if ch == "'":
            if raw[i + 1 : i + 2] == "'":
                chars.append("'")
                i += 2
                continue
            return "".join(chars), raw[i + 1 :]
        chars.append(ch)
        i += 1
    raise YamlSubsetError("unterminated single-quoted string", line)


def parse_scalar(raw: str, line: int = 0) -> Scalar:
    """Convert the text after ``key:`` into a typed scalar.

    ``raw`` may carry surrounding whitespace and an inline comment.
    An empty value yields ``None``.
    """
    if not isinstance(raw, str):
        raise TypeError(f"raw must be str, got {type(raw).__name__}")
    if isinstance(line, bool) or not isinstance(line, int) or line < 0:
        raise ValueError(f"line must be a non-negative int, got {line!r}")
    text = raw.strip()
    if text[:1] in {'"', "'"}:
        parser = _parse_double_quoted if text[0] == '"' else _parse_single_quoted
        value, rest = parser(text, line)
        if _strip_inline_comment(rest.strip()):
            raise YamlSubsetError("unexpected text after closing quote", line)
        return value
    text = _strip_inline_comment(text).rstrip()
    if not text or text in _NULLS:
        return None
    if text in _BOOLS:
        return _BOOLS[text]
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    if text[0] in "[]{}&*!|>%@`" or text.startswith("- ") or text == "-":
        raise YamlSubsetError(f"unsupported YAML syntax in value {text!r}", line)
    return text


def _split_line(content: str, line: int) -> tuple[str, str]:
    key, sep, rest = content.partition(":")
    if not sep:
        raise YamlSubsetError("expected 'key: value'", line)
    key = key.rstrip()
    if not _KEY_RE.fullmatch(key):
        raise YamlSubsetError(f"invalid key {key!r}", line)
    if rest and not rest[0].isspace():
        raise YamlSubsetError("expected a space after ':'", line)
    return key, rest


def parse(text: str) -> ParseResult:
    """Parse ``text`` into a :class:`ParseResult`.

    Empty or comment-only input yields an empty mapping.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    text = text.removeprefix(_BOM)

    root: dict[str, Value] = {}
    # Stack of (mapping, path) for each open nesting level; index == depth.
    stack: list[tuple[dict[str, Value], tuple[str, ...]]] = [(root, ())]
    entries: list[Entry] = []
    # A "key:" line awaiting an indented block: (parent mapping, key, index into entries).
    pending: tuple[dict[str, Value], str, int] | None = None

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        if stripped[0] == "\t":
            raise YamlSubsetError("tabs are not allowed in indentation", lineno)
        indent = len(line) - len(stripped)
        if indent % INDENT_WIDTH:
            raise YamlSubsetError(
                f"indentation must be a multiple of {INDENT_WIDTH} spaces", lineno
            )
        depth = indent // INDENT_WIDTH

        if pending is not None:
            parent, pending_key, entry_index = pending
            pending = None
            if depth == len(stack):
                child: dict[str, Value] = {}
                parent[pending_key] = child
                stack.append((child, stack[-1][1] + (pending_key,)))
                entries[entry_index] = replace(entries[entry_index], is_mapping=True)
        if depth >= len(stack):
            raise YamlSubsetError("unexpected indentation", lineno)
        del stack[depth + 1 :]

        mapping, path = stack[-1]
        key, rest = _split_line(stripped.rstrip(), lineno)
        if key in mapping:
            raise YamlSubsetError(f"duplicate key {'.'.join(path + (key,))!r}", lineno)

        value = parse_scalar(rest, lineno)
        opens_block = not _strip_inline_comment(rest.strip())
        mapping[key] = value
        entries.append(Entry(path + (key,), value, lineno))
        if opens_block:
            pending = (mapping, key, len(entries) - 1)

    return ParseResult(root, tuple(entries))


def loads(text: str) -> dict[str, Value]:
    """Parse ``text`` and return only the nested mapping."""
    return parse(text).data
