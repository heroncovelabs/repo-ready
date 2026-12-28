"""Parse a small, deterministic subset of YAML used for flat or nested config.

Supported syntax (variant d28d-106):

- ``key: value`` pairs, where keys match ``[A-Za-z_][A-Za-z0-9_-]*``;
- nested mappings opened by ``key:`` followed by lines indented with more
  spaces (tabs are rejected); a ``key:`` with no indented block is ``None``;
- blank lines, full-line ``#`` comments and inline `` # `` comments;
- typed scalars: ``null``/``~`` -> ``None``, ``true``/``false`` -> ``bool``,
  decimal integers, decimal floats (optional exponent), and strings, either
  plain or quoted (``"..."`` with ``\\\\ \\" \\n \\t \\r`` escapes, ``'...'``
  with ``''`` for a literal quote).

Everything else (sequences, flow collections, anchors, tags, block scalars,
document markers, duplicate keys, inconsistent indentation) raises
``YamlSubsetError`` carrying the 1-based line number.  Mapping order and the
order of ``ParsedConfig.entries`` always follow the source text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Union

Scalar = Union[str, int, float, bool, None]
Value = Union[Scalar, dict[str, "Value"]]

_KEY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):(.*)\Z")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\Z")
_FLOAT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][-+]?[0-9]+)?\Z")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`,")


class YamlSubsetError(ValueError):
    """Raised when the input is outside the supported subset."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class ConfigEntry:
    """One scalar leaf: its key path, typed value and source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def key(self) -> str:
        """The key path joined with dots, e.g. ``"server.port"``."""
        return ".".join(self.path)


@dataclass(frozen=True)
class ParsedConfig:
    """The parsed mapping plus every scalar leaf in source order."""

    data: dict[str, Value]
    entries: tuple[ConfigEntry, ...]


@dataclass
class _Frame:
    indent: int
    mapping: dict[str, Value]
    path: tuple[str, ...]
    key_lines: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Pending:
    """A ``key:`` line whose value depends on whether an indented block follows."""

    frame: _Frame
    key: str
    line: int


def parse_config(text: str) -> ParsedConfig:
    """Parse ``text`` into a ``ParsedConfig``.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``YamlSubsetError``
    for any syntax outside the supported subset.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    root: dict[str, Value] = {}
    stack = [_Frame(indent=0, mapping=root, path=())]
    entries: list[ConfigEntry] = []
    pending: _Pending | None = None

    for lineno, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.removesuffix("\r")
        content = line.lstrip(" ")
        if not content.strip() or content.startswith("#"):
            continue
        if content.startswith("\t"):
            raise YamlSubsetError(lineno, "tabs are not allowed for indentation")
        indent = len(line) - len(content)

        if pending is not None:
            if indent > pending.frame.indent:
                child: dict[str, Value] = {}
                pending.frame.mapping[pending.key] = child
                stack.append(_Frame(indent, child, pending.frame.path + (pending.key,)))
            else:
                entries.append(ConfigEntry(pending.frame.path + (pending.key,), None, pending.line))
            pending = None

        dedented = indent < stack[-1].indent
        while indent < stack[-1].indent:
            stack.pop()
        frame = stack[-1]
        if indent != frame.indent:
            reason = "unindent does not match any outer level" if dedented else "unexpected indentation"
            raise YamlSubsetError(lineno, reason)

        key, raw_value = _split_key(content, lineno)
        if key in frame.key_lines:
            raise YamlSubsetError(
                lineno, f"duplicate key {key!r} (first defined on line {frame.key_lines[key]})"
            )
        frame.key_lines[key] = lineno

        is_empty, value = _parse_value(raw_value, lineno)
        frame.mapping[key] = value
        if is_empty:
            pending = _Pending(frame, key, lineno)
        else:
            entries.append(ConfigEntry(frame.path + (key,), value, lineno))

    if pending is not None:
        entries.append(ConfigEntry(pending.frame.path + (pending.key,), None, pending.line))
    return ParsedConfig(data=root, entries=tuple(entries))


def _split_key(content: str, lineno: int) -> tuple[str, str]:
    if content == "-" or content.startswith("- "):
        raise YamlSubsetError(lineno, "sequences are not supported")
    if content.startswith(("---", "...")):
        raise YamlSubsetError(lineno, "document markers are not supported")
    match = _KEY_RE.match(content)
    if match is None:
        raise YamlSubsetError(lineno, "expected 'key: value'")
    key, rest = match.groups()
    if rest and not rest[0].isspace():
        raise YamlSubsetError(lineno, "expected a space after ':'")
    return key, rest.strip()


def _parse_value(raw: str, lineno: int) -> tuple[bool, Scalar]:
    """Return ``(is_empty, value)`` for the text after ``key:``."""
    if raw[:1] in ("'", '"'):
        value, remainder = _read_quoted(raw, lineno)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise YamlSubsetError(lineno, "unexpected text after quoted string")
        return False, value

    comment = raw.find(" #")
    plain = (raw if comment < 0 else raw[:comment]).strip()
    if plain.startswith("#"):
        plain = ""
    if not plain:
        return True, None
    if plain[0] in _RESERVED_STARTS or plain == "-" or plain.startswith("- "):
        raise YamlSubsetError(lineno, f"unsupported syntax starting with {plain[0]!r}")
    return False, _typed_scalar(plain)


def _typed_scalar(plain: str) -> Scalar:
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


def _read_quoted(text: str, lineno: int) -> tuple[str, str]:
    """Decode the quoted string at the start of ``text``; return it and the rest."""
    quote = text[0]
    chars: list[str] = []
    i = 1
    while i < len(text):
        ch = text[i]
        if quote == "'" and ch == "'":
            if text[i + 1 : i + 2] == "'":
                chars.append("'")
                i += 2
                continue
            return "".join(chars), text[i + 1 :]
        if quote == '"' and ch == "\\":
            escape = text[i + 1 : i + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(lineno, f"unknown escape sequence '\\{escape}'")
            chars.append(_ESCAPES[escape])
            i += 2
            continue
        if quote == '"' and ch == '"':
            return "".join(chars), text[i + 1 :]
        chars.append(ch)
        i += 1
    raise YamlSubsetError(lineno, "unterminated quoted string")
