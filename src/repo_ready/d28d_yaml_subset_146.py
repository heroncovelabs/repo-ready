"""Parse a small, deterministic subset of YAML used for flat/nested config.

Supported syntax, one construct per line:

- ``key: value`` sets a scalar; ``key:`` followed by lines indented exactly
  two more spaces opens a nested mapping, otherwise the value is ``None``;
- keys match ``[A-Za-z_][A-Za-z0-9_-]*`` and must be unique per mapping;
- indentation uses spaces only, in steps of ``INDENT`` (two) spaces;
- blank lines and ``#`` comments (whole-line, or after whitespace following a
  plain value) are ignored.

Scalars are typed: ``null``/``~`` become ``None``, ``true``/``false`` become
``bool``, decimal integers become ``int``, decimal floats (optional exponent)
become ``float``, and anything else is a ``str``.  Double-quoted strings
support ``\\\\``, ``\\"``, ``\\n`` and ``\\t`` escapes; single-quoted strings
use ``''`` for a literal quote.  Quoted values are always strings.

Sequences, flow collections, anchors, tags, block scalars and multiple
documents are rejected.  Every syntax problem raises ``YamlSubsetError``
carrying the 1-based line number.  Mappings keep document order, so the same
text always yields an identical result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Union

INDENT = 2

Scalar = Union[str, int, float, bool, None]
Value = Union[Scalar, "dict[str, Value]"]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_INT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][-+]?[0-9]+)?")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_UNSUPPORTED_PREFIXES = ("[", "{", "|", ">", "&", "*", "!", "%", "@", "`")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t"}


class YamlSubsetError(ValueError):
    """Raised when the input text is outside the supported subset."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """One scalar leaf: its key path from the root, typed value and line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class ConfigDocument:
    """Parsed document: nested ``data`` plus leaf ``entries`` in source order."""

    data: dict[str, Value] = field(hash=False)
    entries: tuple[ConfigEntry, ...]

    def lookup(self, dotted_key: str) -> Value:
        """Return the value at ``a.b.c``; raise ``KeyError`` if absent."""
        if not isinstance(dotted_key, str) or not dotted_key:
            raise ValueError("dotted_key must be a non-empty string")
        node: Value = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(dotted_key)
            node = node[part]
        return node


def parse_yaml_subset(text: str) -> ConfigDocument:
    """Parse ``text`` into a ``ConfigDocument``.

    Raises ``TypeError`` for non-string input and ``YamlSubsetError`` for any
    syntax error.  Empty or comment-only input yields an empty document.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    root: dict[str, Value] = {}
    # Open mappings as (indent, mapping, key path); the root is always first.
    stack: list[tuple[int, dict[str, Value], tuple[str, ...]]] = [(0, root, ())]
    entries: list[ConfigEntry] = []
    # A ``key:`` line whose value depends on whether a nested block follows.
    pending: tuple[int, str, int] | None = None  # (indent, key, line)

    def close_pending() -> None:
        nonlocal pending
        if pending is not None:
            _, key, line = pending
            _, mapping, path = stack[-1]
            mapping[key] = None
            entries.append(ConfigEntry(path + (key,), None, line))
            pending = None

    for lineno, raw in enumerate(text.split("\n"), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        stripped = line.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        if stripped[0].isspace():
            raise YamlSubsetError(lineno, "indentation must use spaces only")
        indent = len(line) - len(stripped)
        if indent % INDENT:
            raise YamlSubsetError(lineno, f"indentation must be a multiple of {INDENT} spaces")

        if pending is not None and indent == pending[0] + INDENT:
            _, key, _ = pending
            _, parent, path = stack[-1]
            child: dict[str, Value] = {}
            parent[key] = child
            stack.append((indent, child, path + (key,)))
            pending = None
        else:
            close_pending()
            if indent > stack[-1][0]:
                raise YamlSubsetError(lineno, "unexpected indentation")
            while stack[-1][0] > indent:
                stack.pop()

        key, rest = _split_key(stripped, lineno)
        _, mapping, path = stack[-1]
        if key in mapping:
            raise YamlSubsetError(lineno, f"duplicate key {key!r}")
        if not rest:
            pending = (indent, key, lineno)
            continue
        value = _parse_scalar(rest, lineno)
        mapping[key] = value
        entries.append(ConfigEntry(path + (key,), value, lineno))

    close_pending()
    return ConfigDocument(root, tuple(entries))


def _split_key(content: str, lineno: int) -> tuple[str, str]:
    key, sep, rest = content.partition(":")
    if not sep:
        raise YamlSubsetError(lineno, "expected 'key: value'")
    key = key.rstrip(" ")
    if not key:
        raise YamlSubsetError(lineno, "empty key")
    if not _KEY_RE.fullmatch(key):
        raise YamlSubsetError(lineno, f"invalid key {key!r}")
    if rest and not rest.startswith(" "):
        raise YamlSubsetError(lineno, "expected a space after ':'")
    rest = rest.strip(" ")
    if rest.startswith("#"):
        rest = ""
    return key, rest


def _parse_scalar(text: str, lineno: int) -> Scalar:
    if text[0] == '"':
        return _parse_double_quoted(text, lineno)
    if text[0] == "'":
        return _parse_single_quoted(text, lineno)
    if text.startswith(_UNSUPPORTED_PREFIXES):
        raise YamlSubsetError(lineno, f"unsupported value syntax {text[0]!r}")

    comment = _INLINE_COMMENT_RE.search(text)
    if comment:
        text = text[: comment.start()].rstrip()
    if text in ("null", "~"):
        return None
    if text in ("true", "false"):
        return text == "true"
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    return text


def _parse_double_quoted(text: str, lineno: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            _check_after_quote(text[index + 1 :], lineno)
            return "".join(chars)
        if char == "\\":
            escape = text[index + 1 : index + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(lineno, f"invalid escape sequence '\\{escape}'")
            chars.append(_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(lineno, "unterminated double-quoted string")


def _parse_single_quoted(text: str, lineno: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_after_quote(text[index + 1 :], lineno)
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(lineno, "unterminated single-quoted string")


def _check_after_quote(trailing: str, lineno: int) -> None:
    remainder = trailing.lstrip(" ")
    if remainder and not (trailing.startswith(" ") and remainder.startswith("#")):
        raise YamlSubsetError(lineno, "unexpected characters after quoted string")
