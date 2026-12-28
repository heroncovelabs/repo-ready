"""Parser for a small, deterministic YAML-like key-value config subset.

The supported subset (variant d28d-126) is deliberately narrow:

* one ``key: value`` pair per line; keys match ``[A-Za-z_][A-Za-z0-9_-]*``;
* nesting by indentation of exactly two spaces per level (tabs are rejected);
  a ``key:`` line with no value opens a nested mapping when the next line is
  indented one level deeper, and is ``None`` otherwise;
* blank lines and ``#`` comments (whole-line, or after whitespace following an
  unquoted value) are ignored;
* typed scalars: ``null``/``~`` -> ``None``, ``true``/``false`` -> ``bool``,
  decimal integers -> ``int``, decimal floats -> ``float``, and otherwise
  strings, either plain or quoted (``"..."`` with ``\\\\ \\" \\n \\t \\r``
  escapes, ``'...'`` with ``''`` for a literal quote).

Sequences, flow collections, anchors, tags, block scalars and duplicate keys
are rejected with :class:`YamlSubsetError`, which carries the 1-based line
number.  Mappings preserve document order, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

__all__ = [
    "INDENT_WIDTH",
    "ConfigEntry",
    "Scalar",
    "Value",
    "YamlSubsetError",
    "parse_config",
    "parse_entries",
]

INDENT_WIDTH = 2

Scalar = Union[str, int, float, bool, None]
Value = Union[Scalar, "dict[str, Value]"]

_KEY_LINE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):(?:[ ]+(.*))?")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)")
_CONSTANTS: dict[str, Scalar] = {"null": None, "~": None, "true": True, "false": False}
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`")


class YamlSubsetError(ValueError):
    """Raised for input outside the supported subset; ``line`` is 1-based."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """A leaf scalar with its full key path and the line it was defined on."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass
class _OpenKey:
    parent: dict[str, Value]
    path: tuple[str, ...]
    line: int


def parse_config(text: str) -> dict[str, Value]:
    """Parse ``text`` into nested dictionaries in document order."""
    return _parse(text)[0]


def parse_entries(text: str) -> tuple[ConfigEntry, ...]:
    """Parse ``text`` into its leaf entries in document order."""
    return _parse(text)[1]


def _parse(text: str) -> tuple[dict[str, Value], tuple[ConfigEntry, ...]]:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    root: dict[str, Value] = {}
    entries: list[ConfigEntry] = []
    # stack[level] is the mapping receiving keys at that indentation level.
    stack: list[tuple[dict[str, Value], tuple[str, ...]]] = [(root, ())]
    open_key: _OpenKey | None = None

    def close_as_null(key: _OpenKey) -> None:
        key.parent[key.path[-1]] = None
        entries.append(ConfigEntry(key.path, None, key.line))

    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.removesuffix("\r")
        content = line.lstrip(" ")
        if not content.strip() or content.startswith("#"):
            continue
        if content.startswith("\t"):
            raise YamlSubsetError(number, "tabs are not allowed in indentation")
        indent = len(line) - len(content)
        if indent % INDENT_WIDTH:
            raise YamlSubsetError(number, f"indentation must be a multiple of {INDENT_WIDTH} spaces")
        level = indent // INDENT_WIDTH

        if open_key is not None:
            if level == len(stack):
                child: dict[str, Value] = {}
                open_key.parent[open_key.path[-1]] = child
                stack.append((child, open_key.path))
            else:
                close_as_null(open_key)
            open_key = None
        if level >= len(stack):
            raise YamlSubsetError(number, "unexpected indentation")
        del stack[level + 1 :]
        mapping, prefix = stack[level]

        key, rest = _split_key(number, content.rstrip(" \t"))
        if key in mapping:
            raise YamlSubsetError(number, f"duplicate key {key!r}")
        path = prefix + (key,)
        has_value, value = _parse_value(number, rest)
        if has_value:
            mapping[key] = value
            entries.append(ConfigEntry(path, value, number))
        else:
            mapping[key] = None  # reserve the key position; finalised later
            open_key = _OpenKey(mapping, path, number)

    if open_key is not None:
        close_as_null(open_key)
    return root, tuple(entries)


def _split_key(number: int, content: str) -> tuple[str, str]:
    match = _KEY_LINE_RE.fullmatch(content)
    if match is not None:
        return match.group(1), match.group(2) or ""
    if content == "-" or content.startswith("- "):
        raise YamlSubsetError(number, "sequences are not supported")
    if ":" not in content:
        raise YamlSubsetError(number, "expected 'key: value'")
    raise YamlSubsetError(number, "invalid key or missing space after ':'")


def _parse_value(number: int, rest: str) -> tuple[bool, Scalar]:
    """Return ``(has_value, value)``; ``has_value`` is false for ``key:``."""
    if rest.startswith('"'):
        return True, _parse_double_quoted(number, rest)
    if rest.startswith("'"):
        return True, _parse_single_quoted(number, rest)
    plain = _strip_comment(rest)
    if not plain:
        return False, None
    if plain[0] in _RESERVED_STARTS:
        raise YamlSubsetError(number, f"unsupported syntax starting with {plain[0]!r}")
    if plain == "-" or plain.startswith("- "):
        raise YamlSubsetError(number, "sequences are not supported")
    if ": " in plain or plain.endswith(":"):
        raise YamlSubsetError(number, "nested mappings must start on a new line")
    if plain in _CONSTANTS:
        return True, _CONSTANTS[plain]
    if _INT_RE.fullmatch(plain):
        return True, int(plain)
    if _FLOAT_RE.fullmatch(plain):
        return True, float(plain)
    return True, plain


def _strip_comment(text: str) -> str:
    if text.startswith("#"):
        return ""
    match = re.search(r"[ \t]#", text)
    if match is not None:
        text = text[: match.start()]
    return text.rstrip(" \t")


def _check_trailing(number: int, trailing: str) -> None:
    if trailing and not re.fullmatch(r"[ \t]+(?:#.*)?", trailing):
        raise YamlSubsetError(number, "unexpected text after closing quote")


def _parse_double_quoted(number: int, rest: str) -> str:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == '"':
            _check_trailing(number, rest[index + 1 :])
            return "".join(chars)
        if char == "\\":
            escape = rest[index + 1 : index + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(number, "invalid escape sequence")
            chars.append(_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated double-quoted string")


def _parse_single_quoted(number: int, rest: str) -> str:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "'":
            if rest[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_trailing(number, rest[index + 1 :])
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated single-quoted string")
