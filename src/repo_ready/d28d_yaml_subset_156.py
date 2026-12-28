"""Parse a small, deterministic subset of YAML used for key-value config.

Supported syntax, one ``key: value`` pair per line:

* Keys match ``[A-Za-z_][A-Za-z0-9_-]*`` and must be unique within their
  mapping.
* ``key:`` with nothing after it opens a nested mapping when the following
  line is indented deeper; otherwise the key's value is ``None``.  Siblings
  must share the same indentation, and a dedent must return to an enclosing
  level.  Indentation uses spaces only.
* Scalars are typed: ``null``/``~`` -> ``None``, ``true``/``false`` -> bool,
  decimal integers -> int, decimal floats -> float, and anything else -> str.
  Double-quoted strings support ``\\\\``, ``\\"``, ``\\n``, ``\\t`` and
  ``\\r`` escapes; single-quoted strings support ``''``.  Quoting always
  yields a string.
* Blank lines and ``#`` comments (whole-line, or after whitespace following a
  value) are ignored.

Sequences, flow collections, anchors, tags and block scalars are rejected
with a :class:`YamlSubsetError` that carries the 1-based line number.
Mappings preserve document order, so output is deterministic.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Union

Scalar = Union[None, bool, int, float, str]
ConfigValue = Union[Scalar, dict[str, "ConfigValue"]]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"[-+]?(?:[0-9]+\.[0-9]+(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+)")
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`,")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}
_BOM = chr(0xFEFF)


class YamlSubsetError(ValueError):
    """Raised for syntax errors; ``line`` is the 1-based source line."""

    def __init__(self, line: int, reason: str) -> None:
        self.line = line
        self.reason = reason
        super().__init__(f"line {line}: {reason}")


@dataclass(frozen=True)
class ConfigEntry:
    """A leaf value, the key path leading to it, and its source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def key(self) -> str:
        """The dotted form of :attr:`path`, e.g. ``"server.port"``."""
        return ".".join(self.path)


@dataclass(frozen=True)
class _Level:
    indent: int
    path: tuple[str, ...]


@dataclass(frozen=True)
class _Header:
    indent: int
    path: tuple[str, ...]
    line: int


def parse_entries(text: str) -> tuple[ConfigEntry, ...]:
    """Return every leaf entry of ``text`` in document order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    entries: list[ConfigEntry] = []
    levels = [_Level(0, ())]
    seen: dict[tuple[str, ...], int] = {}
    header: _Header | None = None

    for lineno, raw in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        line = raw.removesuffix("\r")
        content = line.lstrip(" ")
        if not content.strip() or content.startswith("#"):
            continue
        if content[0].isspace():
            raise YamlSubsetError(lineno, "indentation must use spaces only")
        indent = len(line) - len(content)

        if header is not None:
            if indent > header.indent:
                levels.append(_Level(indent, header.path))
            else:
                entries.append(ConfigEntry(header.path, None, header.line))
            header = None
        if indent > levels[-1].indent:
            raise YamlSubsetError(lineno, "unexpected indentation")
        while indent < levels[-1].indent:
            levels.pop()
        if indent != levels[-1].indent:
            raise YamlSubsetError(lineno, "indentation does not match any enclosing level")

        key, rest = _split_pair(content.rstrip(), lineno)
        path = levels[-1].path + (key,)
        if path in seen:
            raise YamlSubsetError(lineno, f"duplicate key {'.'.join(path)!r} (first defined on line {seen[path]})")
        seen[path] = lineno
        if not rest or rest.startswith("#"):
            header = _Header(indent, path, lineno)
        else:
            entries.append(ConfigEntry(path, _parse_scalar(rest, lineno), lineno))

    if header is not None:
        entries.append(ConfigEntry(header.path, None, header.line))
    return tuple(entries)


def parse_config(text: str) -> dict[str, ConfigValue]:
    """Parse ``text`` into nested dicts that preserve document order."""
    root: dict[str, ConfigValue] = {}
    for entry in parse_entries(text):
        mapping = root
        for part in entry.path[:-1]:
            mapping = mapping.setdefault(part, {})  # type: ignore[assignment]
        mapping[entry.path[-1]] = entry.value
    return root


def _split_pair(content: str, lineno: int) -> tuple[str, str]:
    if content == "-" or content.startswith("- "):
        raise YamlSubsetError(lineno, "sequences are not supported")
    key, colon, rest = content.partition(":")
    if not colon:
        raise YamlSubsetError(lineno, "expected 'key: value'")
    if not _KEY_RE.fullmatch(key):
        raise YamlSubsetError(lineno, f"invalid key {key!r}")
    if rest and rest[0] != " ":
        raise YamlSubsetError(lineno, "expected a space after ':'")
    return key, rest.strip()


def _parse_scalar(text: str, lineno: int) -> Scalar:
    if text[0] == '"':
        value, end = _read_double_quoted(text, lineno)
    elif text[0] == "'":
        value, end = _read_single_quoted(text, lineno)
    else:
        return _parse_plain(text, lineno)
    tail = text[end:]
    if tail.strip() and not (tail[0] == " " and tail.lstrip().startswith("#")):
        raise YamlSubsetError(lineno, "unexpected content after quoted string")
    return value


def _read_double_quoted(text: str, lineno: int) -> tuple[str, int]:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return "".join(chars), index + 1
        if char == "\\":
            escape = text[index + 1 : index + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(lineno, f"unsupported escape sequence '\\{escape}'")
            chars.append(_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(lineno, "unterminated double-quoted string")


def _read_single_quoted(text: str, lineno: int) -> tuple[str, int]:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1 : index + 2] != "'":
                return "".join(chars), index + 1
            index += 1
        chars.append(char)
        index += 1
    raise YamlSubsetError(lineno, "unterminated single-quoted string")


def _parse_plain(text: str, lineno: int) -> Scalar:
    value = text.split(" #", 1)[0].rstrip()
    if value[0] in _RESERVED_STARTS:
        raise YamlSubsetError(lineno, f"unsupported syntax starting with {value[0]!r}")
    if ": " in value or value.endswith(":"):
        raise YamlSubsetError(lineno, "nested mappings must start on a new line")
    if value in ("null", "~"):
        return None
    if value in ("true", "false"):
        return value == "true"
    if _INT_RE.fullmatch(value):
        return int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if not math.isfinite(number):
            raise YamlSubsetError(lineno, f"float out of range: {value!r}")
        return number
    return value
