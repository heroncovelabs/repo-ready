"""Parse a deterministic subset of YAML: nested key-value mappings.

Pure standard library.  :func:`parse_yaml_subset` accepts text made of:

- ``key: value`` entries, where ``key`` is a non-empty bare token without
  ``:`` or ``#`` and whitespace at its ends is ignored;
- nested mappings expressed by a key with an empty value followed by lines
  indented deeper than that key (indentation uses spaces only, and each
  nesting level must be indented by at least one space more than its parent);
- blank lines and full-line comments starting with ``#``;
- trailing comments after a value, introduced by `` #`` (space, hash);
- typed scalars: ``null``/``~``, ``true``/``false``, integers, floats, and
  quoted or plain strings.  Double-quoted strings honour the escapes ``\\n``,
  ``\\t``, ``\\"`` and ``\\\\``; single-quoted strings accept ``''`` as a quote.

Lists, anchors, multi-line scalars and flow collections are not supported and
raise :class:`YamlSubsetError`.

Every parsed entry records the 1-based line number where its key appears, so
callers can report precise locations.  Syntax problems raise
:class:`YamlSubsetError` carrying the offending line number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "Scalar",
    "YamlEntry",
    "YamlMapping",
    "YamlSubsetError",
    "parse_yaml_subset",
    "flatten_yaml_subset",
]

Scalar = Union[None, bool, int, float, str]

_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")
_INT_RE = re.compile(r"^[+-]?(0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(0|[1-9][0-9]*)\.[0-9]+([eE][+-]?[0-9]+)?$")


class YamlSubsetError(ValueError):
    """Raised for malformed input; ``line`` is the 1-based line number or ``None``."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        if line is None:
            super().__init__(message)
        else:
            super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class YamlEntry:
    """A scalar value or a nested mapping, with the line its key appeared on."""

    key: str
    line: int
    value: Scalar | "YamlMapping"


@dataclass(frozen=True)
class YamlMapping:
    """An ordered mapping of keys to :class:`YamlEntry` objects."""

    entries: tuple[YamlEntry, ...] = field(default_factory=tuple)

    def get(self, key: str) -> YamlEntry | None:
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None


def _parse_scalar(text: str, line: int) -> Scalar:
    if text == "":
        return None
    if text[0] in "\"'":
        return _parse_quoted(text, line)
    if text[0] in "[]{}":
        raise YamlSubsetError("flow collections are not supported", line)
    if text in ("null", "~"):
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text


def _parse_quoted(text: str, line: int) -> str:
    quote = text[0]
    out: list[str] = []
    i = 1
    if quote == "'":
        while i < len(text):
            ch = text[i]
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                if i + 1 != len(text):
                    raise YamlSubsetError("unexpected text after closing quote", line)
                return "".join(out)
            out.append(ch)
            i += 1
        raise YamlSubsetError("unterminated single-quoted string", line)
    escapes = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            if i + 1 >= len(text) or text[i + 1] not in escapes:
                raise YamlSubsetError("invalid escape in double-quoted string", line)
            out.append(escapes[text[i + 1]])
            i += 2
            continue
        if ch == '"':
            if i + 1 != len(text):
                raise YamlSubsetError("unexpected text after closing quote", line)
            return "".join(out)
        out.append(ch)
        i += 1
    raise YamlSubsetError("unterminated double-quoted string", line)


def _strip_comment(text: str) -> str:
    """Remove a trailing comment that is not inside a quoted string."""
    quote = ""
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = ""
            elif ch == "\\" and quote == '"':
                continue
            continue
        if ch in "\"'" and (i == 0 or text[i - 1] in " :"):
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip()
    return text.rstrip()


def _tokenize(text: str) -> list[tuple[int, int, str]]:
    """Return ``(line_number, indent, content)`` for each significant line."""
    tokens: list[tuple[int, int, str]] = []
    for number, raw in enumerate(text.split("\n"), start=1):
        raw = raw.rstrip("\r")
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise YamlSubsetError("tabs are not allowed for indentation", number)
        stripped = raw.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        content = _strip_comment(raw.lstrip(" "))
        tokens.append((number, indent, content))
    return tokens


def _split_entry(content: str, line: int) -> tuple[str, str]:
    if ":" not in content:
        raise YamlSubsetError(f"expected 'key: value', got {content!r}", line)
    key, _, rest = content.partition(":")
    key = key.strip()
    if not _KEY_RE.match(key):
        raise YamlSubsetError(f"invalid key {key!r}", line)
    if rest and not rest.startswith((" ", "\t")):
        raise YamlSubsetError("missing space after ':'", line)
    return key, rest.strip()


def _parse_block(
    tokens: list[tuple[int, int, str]], pos: int, indent: int, seen_keys: set[str] | None
) -> tuple[YamlMapping, int]:
    entries: list[YamlEntry] = []
    keys: set[str] = set()
    while pos < len(tokens):
        number, level, content = tokens[pos]
        if level < indent:
            break
        if level > indent:
            raise YamlSubsetError("unexpected indentation", number)
        key, rest = _split_entry(content, number)
        if key in keys:
            raise YamlSubsetError(f"duplicate key {key!r}", number)
        keys.add(key)
        pos += 1
        if rest:
            entries.append(YamlEntry(key, number, _parse_scalar(rest, number)))
            continue
        if pos < len(tokens) and tokens[pos][1] > indent:
            child_indent = tokens[pos][1]
            child, pos = _parse_block(tokens, pos, child_indent, None)
            entries.append(YamlEntry(key, number, child))
        else:
            entries.append(YamlEntry(key, number, None))
    return YamlMapping(tuple(entries)), pos


def parse_yaml_subset(text: str) -> YamlMapping:
    """Parse ``text`` into a :class:`YamlMapping`.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`YamlSubsetError` for any syntax problem.  Empty or comment-only
    input yields an empty mapping.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        return YamlMapping(())
    first_indent = tokens[0][1]
    if first_indent != 0:
        raise YamlSubsetError("top-level entries must not be indented", tokens[0][0])
    mapping, pos = _parse_block(tokens, 0, 0, None)
    if pos < len(tokens):
        raise YamlSubsetError("unexpected indentation", tokens[pos][0])
    return mapping


def flatten_yaml_subset(mapping: YamlMapping, prefix: str = "") -> list[tuple[str, Scalar, int]]:
    """Flatten nested mappings into ``(dotted_key, scalar, line)`` tuples.

    Keys are joined with ``.``; the result keeps document order.  Entries with
    an empty value are returned with ``None``.
    """
    if not isinstance(mapping, YamlMapping):
        raise TypeError(f"mapping must be a YamlMapping, got {type(mapping).__name__}")
    if not isinstance(prefix, str):
        raise TypeError(f"prefix must be a str, got {type(prefix).__name__}")
    rows: list[tuple[str, Scalar, int]] = []
    for entry in mapping.entries:
        dotted = f"{prefix}.{entry.key}" if prefix else entry.key
        if isinstance(entry.value, YamlMapping):
            rows.extend(flatten_yaml_subset(entry.value, dotted))
        else:
            rows.append((dotted, entry.value, entry.line))
    return rows
