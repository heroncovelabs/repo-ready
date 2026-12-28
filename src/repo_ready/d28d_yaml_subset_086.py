"""Parse a small, deterministic YAML-like subset of nested key-value config.

Supported syntax, one ``key: value`` pair per line:

- keys match ``[A-Za-z_][A-Za-z0-9_.-]*`` and must be unique within their
  mapping;
- ``key:`` with no value opens a nested mapping when the next significant line
  is indented exactly two spaces deeper, otherwise its value is ``None``;
- indentation uses spaces only, in steps of two;
- blank lines and ``#`` comments (whole-line, or after whitespace following a
  value) are ignored;
- scalars are typed: ``null``/``~`` -> ``None``, ``true``/``false`` -> ``bool``,
  decimal integers -> ``int``, decimal floats -> ``float``, single- or
  double-quoted strings -> ``str`` (with ``''`` and ``\\" \\\\ \\n \\t \\r``
  escapes respectively), anything else -> plain ``str``.

Sequences, flow collections, anchors, tags and block scalars are rejected.
Integers with leading zeros (``007``) stay strings so values never change
meaning silently.  Mappings preserve source order, and ``ConfigDocument.entries``
lists every leaf value with its key path and 1-based line number.  Any
violation raises ``ConfigSyntaxError`` carrying the offending line number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INDENT_STEP = 2

Scalar = None | bool | int | float | str
ConfigValue = Scalar | dict[str, "ConfigValue"]

_KEY_LINE = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*):(?P<rest>.*)")
_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)")
_COMMENT = re.compile(r"(?:^|\s)#")
_NULLS = frozenset({"null", "Null", "NULL", "~"})
_TRUES = frozenset({"true", "True", "TRUE"})
_FALSES = frozenset({"false", "False", "FALSE"})
_UNSUPPORTED_STARTS = frozenset("[]{}&*!|>@`%")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}


class ConfigSyntaxError(ValueError):
    """Raised when the input violates the supported subset."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """One leaf value, addressed by its key path from the document root."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class ConfigDocument:
    """A parsed document: nested ``data`` plus its leaves in source order."""

    data: dict[str, ConfigValue]
    entries: tuple[ConfigEntry, ...]


@dataclass
class _Frame:
    indent: int
    mapping: dict[str, ConfigValue]
    path: tuple[str, ...]


@dataclass
class _Pending:
    frame: _Frame
    key: str
    line: int


def parse_config(text: str) -> ConfigDocument:
    """Parse ``text`` into a ``ConfigDocument``; raise ``ConfigSyntaxError`` if malformed."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    root: dict[str, ConfigValue] = {}
    stack = [_Frame(0, root, ())]
    entries: list[ConfigEntry] = []
    pending: _Pending | None = None

    def settle_pending_as_null() -> None:
        assert pending is not None
        entries.append(ConfigEntry(pending.frame.path + (pending.key,), None, pending.line))

    for lineno, line in enumerate(text.splitlines(), start=1):
        body = line.lstrip(" ")
        if not body.strip() or body.startswith("#"):
            continue
        if body[0].isspace():
            raise ConfigSyntaxError(lineno, "indentation must use spaces only")
        indent = len(line) - len(body)
        if indent % INDENT_STEP:
            raise ConfigSyntaxError(lineno, f"indentation must be a multiple of {INDENT_STEP} spaces")

        if pending is not None and indent == pending.frame.indent + INDENT_STEP:
            child: dict[str, ConfigValue] = {}
            pending.frame.mapping[pending.key] = child
            stack.append(_Frame(indent, child, pending.frame.path + (pending.key,)))
        elif indent > stack[-1].indent:
            raise ConfigSyntaxError(lineno, "unexpected indentation")
        elif pending is not None:
            settle_pending_as_null()
        pending = None
        while stack[-1].indent > indent:
            stack.pop()
        frame = stack[-1]

        match = _KEY_LINE.fullmatch(body.rstrip())
        if match is None:
            raise ConfigSyntaxError(lineno, "expected 'key: value'")
        key, rest = match["key"], match["rest"]
        if rest and not rest[0].isspace():
            raise ConfigSyntaxError(lineno, "expected a space after ':'")
        if key in frame.mapping:
            raise ConfigSyntaxError(lineno, f"duplicate key {'.'.join(frame.path + (key,))!r}")

        raw = rest.strip()
        if not _strip_comment(raw):
            frame.mapping[key] = None  # replaced by a mapping if an indented block follows
            pending = _Pending(frame, key, lineno)
            continue
        value = _parse_scalar(raw, lineno)
        frame.mapping[key] = value
        entries.append(ConfigEntry(frame.path + (key,), value, lineno))

    if pending is not None:
        settle_pending_as_null()
    return ConfigDocument(root, tuple(entries))


def _strip_comment(raw: str) -> str:
    return _COMMENT.split(raw, maxsplit=1)[0].rstrip()


def _parse_scalar(raw: str, lineno: int) -> Scalar:
    if raw[0] in "\"'":
        value, end = _parse_quoted(raw, lineno)
        if _strip_comment(raw[end:]):
            raise ConfigSyntaxError(lineno, "unexpected characters after quoted string")
        return value

    plain = _strip_comment(raw)
    if plain[0] in _UNSUPPORTED_STARTS or plain == "-" or plain.startswith("- "):
        raise ConfigSyntaxError(lineno, "unsupported value syntax")
    if plain in _NULLS:
        return None
    if plain in _TRUES:
        return True
    if plain in _FALSES:
        return False
    if _INT.fullmatch(plain):
        return int(plain)
    if _FLOAT.fullmatch(plain):
        return float(plain)
    return plain


def _parse_quoted(raw: str, lineno: int) -> tuple[str, int]:
    """Decode the quoted string at the start of ``raw``; return it and the index after it."""
    quote = raw[0]
    chars: list[str] = []
    i = 1
    while i < len(raw):
        char = raw[i]
        if char == quote:
            if quote == "'" and raw[i + 1 : i + 2] == "'":
                chars.append("'")
                i += 2
                continue
            return "".join(chars), i + 1
        if char == "\\" and quote == '"':
            escaped = raw[i + 1 : i + 2]
            if escaped not in _ESCAPES:
                raise ConfigSyntaxError(lineno, f"invalid escape sequence '\\{escaped}'")
            chars.append(_ESCAPES[escaped])
            i += 2
            continue
        chars.append(char)
        i += 1
    raise ConfigSyntaxError(lineno, "unterminated quoted string")
