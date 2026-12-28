"""Parse a small, deterministic subset of YAML used for flat/nested configs.

Supported syntax (variant d28d-006):

- ``key: value`` pairs, one per line; keys match ``[A-Za-z0-9_][A-Za-z0-9_.-]*``;
- nesting by indentation with spaces: a ``key:`` line with nothing after the
  colon opens a mapping when the next content line is indented deeper, and
  is ``None`` otherwise;
- full-line comments and blank lines, plus `` #`` comments after a value;
- typed scalars: ``null``/``~``, ``true``/``false``, decimal integers
  (no leading zeros), floats (``1.5``, ``-.5``, ``2e3``), double-quoted
  strings with ``\\\\ \\" \\n \\t \\r \\0`` escapes, single-quoted strings with
  ``''`` escapes, and anything else as a plain string.

Sequences, flow collections, anchors, tags, block scalars and tabs in
indentation are rejected.  Every syntax problem raises ``YamlSubsetError``
carrying the 1-based line number.  Mappings keep source order, so the same
text always yields the same result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

Scalar = str | int | float | bool | None
ConfigValue = Scalar | dict[str, "ConfigValue"]

_KEY_LINE = re.compile(r"(?P<key>[A-Za-z0-9_][A-Za-z0-9_.-]*):(?P<rest>(?:\s.*)?)")
_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?=[eE]))(?:[eE][-+]?[0-9]+)?")
_NULLS = frozenset({"null", "~"})
_BOOLS = {"true": True, "false": False}
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r", "0": "\0"}
_RESERVED_STARTS = frozenset("[]{}&*!|>%@`")


class YamlSubsetError(ValueError):
    """Raised for text outside the supported subset; ``line`` is 1-based."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """One scalar leaf: its key path from the root, typed value and source line."""

    path: tuple[str, ...]
    value: Scalar
    line: int

    @property
    def dotted_key(self) -> str:
        return ".".join(self.path)


@dataclass
class _Level:
    indent: int
    path: tuple[str, ...]
    keys: set[str]


def parse_entries(text: str) -> tuple[ConfigEntry, ...]:
    """Return every scalar leaf in ``text`` in source order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[ConfigEntry] = []
    stack = [_Level(0, (), set())]
    pending: tuple[str, int, int] | None = None  # key, indent, line of a bare "key:"

    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.removesuffix("\r")
        content = line.lstrip(" ")
        if not content.strip() or content.startswith("#"):
            continue
        indent = len(line) - len(content)
        if content[0].isspace():
            raise YamlSubsetError(number, "indentation must use spaces only")

        if pending is not None:
            key, pending_indent, pending_line = pending
            pending = None
            if indent > pending_indent:
                stack.append(_Level(indent, stack[-1].path + (key,), set()))
            else:
                entries.append(ConfigEntry(stack[-1].path + (key,), None, pending_line))

        while indent < stack[-1].indent:
            stack.pop()
        if indent != stack[-1].indent:
            raise YamlSubsetError(number, "inconsistent indentation")

        key, value_text = _split_key(content.rstrip(), number)
        level = stack[-1]
        if key in level.keys:
            raise YamlSubsetError(number, f"duplicate key {'.'.join(level.path + (key,))!r}")
        level.keys.add(key)
        if value_text:
            entries.append(ConfigEntry(level.path + (key,), _parse_scalar(value_text, number), number))
        else:
            pending = (key, indent, number)

    if pending is not None:
        key, _, pending_line = pending
        entries.append(ConfigEntry(stack[-1].path + (key,), None, pending_line))
    return tuple(entries)


def parse(text: str) -> dict[str, ConfigValue]:
    """Parse ``text`` into nested dicts of typed scalars, in source order."""
    root: dict[str, ConfigValue] = {}
    for entry in parse_entries(text):
        node = root
        for part in entry.path[:-1]:
            child = node.setdefault(part, {})
            assert isinstance(child, dict)
            node = child
        node[entry.path[-1]] = entry.value
    return root


def _split_key(content: str, number: int) -> tuple[str, str]:
    """Split a stripped content line into its key and value text (sans comment)."""
    if content == "-" or content.startswith("- "):
        raise YamlSubsetError(number, "sequences are not supported")
    match = _KEY_LINE.fullmatch(content)
    if match is None:
        raise YamlSubsetError(number, "expected 'key: value'")
    rest = match.group("rest").strip()
    if rest.startswith("#"):
        rest = ""
    return match.group("key"), rest


def _parse_scalar(text: str, number: int) -> Scalar:
    if text[0] == '"':
        return _parse_double_quoted(text, number)
    if text[0] == "'":
        return _parse_single_quoted(text, number)
    if text[0] in _RESERVED_STARTS:
        raise YamlSubsetError(number, f"unsupported syntax starting with {text[0]!r}")
    plain = re.split(r"\s#", text, maxsplit=1)[0].rstrip()
    if plain in _NULLS:
        return None
    if plain in _BOOLS:
        return _BOOLS[plain]
    if _INT.fullmatch(plain):
        return int(plain)
    if _FLOAT.fullmatch(plain):
        return float(plain)
    return plain


def _parse_double_quoted(text: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            _check_trailer(text[index + 1 :], number)
            return "".join(chars)
        if char == "\\":
            escape = text[index + 1 : index + 2]
            if escape not in _ESCAPES:
                raise YamlSubsetError(number, f"invalid escape sequence '\\{escape}'")
            chars.append(_ESCAPES[escape])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated double-quoted string")


def _parse_single_quoted(text: str, number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "'":
            if text[index + 1 : index + 2] == "'":
                chars.append("'")
                index += 2
                continue
            _check_trailer(text[index + 1 :], number)
            return "".join(chars)
        chars.append(char)
        index += 1
    raise YamlSubsetError(number, "unterminated single-quoted string")


def _check_trailer(trailer: str, number: int) -> None:
    """Allow only whitespace and an optional comment after a closing quote."""
    if trailer and not (trailer[0].isspace() and trailer.lstrip().startswith("#")):
        raise YamlSubsetError(number, "unexpected text after closing quote")
