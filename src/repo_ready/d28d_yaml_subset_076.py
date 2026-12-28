"""Parse a deterministic subset of YAML-like key-value configuration.

Pure standard library.  :func:`parse_config` reads text made of ``key: value``
lines, nested one level per two-space indentation step, and returns a
:class:`ConfigDocument` whose entries keep their source line numbers.

Supported syntax:

- blank lines and lines whose first non-space character is ``#`` are ignored;
- ``key:`` with a nested block of deeper-indented lines opens a mapping;
- ``key: value`` defines a scalar;
- indentation must use spaces only, in multiples of two, and may only
  increase by one level (two spaces) at a time;
- keys are non-empty and made of letters, digits, ``_``, ``-`` or ``.``;
- duplicate keys within one mapping are errors.

Scalars are typed: ``null``/``~``/empty -> ``None``; ``true``/``false``
(lower case only) -> ``bool``; decimal integers (optionally signed) -> ``int``;
decimal floats with a dot (optionally signed) -> ``float``; a value wrapped in
matching single or double quotes -> ``str`` without the quotes; anything else
-> ``str``.  Inline flow collections (``[...]``/``{...}``) are not supported
and are reported as syntax errors.

Malformed input raises :class:`ConfigSyntaxError`, which carries the 1-based
``line`` number.  Results are deterministic: entries keep source order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ConfigSyntaxError",
    "ConfigEntry",
    "ConfigDocument",
    "parse_config",
]

Scalar = Union[None, bool, int, float, str]

_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?[0-9]+\.[0-9]+$")


class ConfigSyntaxError(ValueError):
    """Raised for malformed configuration; ``line`` is 1-based."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class ConfigEntry:
    """One key of a parsed document.

    ``value`` is a typed scalar for leaves, or ``None`` for a mapping header
    whose children are in ``children``.
    """

    key: str
    line: int
    depth: int
    value: Scalar = None
    is_mapping: bool = False
    children: tuple["ConfigEntry", ...] = ()


@dataclass(frozen=True)
class ConfigDocument:
    """A parsed configuration: its top-level entries in source order."""

    entries: tuple[ConfigEntry, ...]

    def get(self, path: str) -> Scalar:
        """Return the scalar at dotted ``path`` such as ``"db.port"``.

        Raises :class:`KeyError` when the path does not exist or names a mapping.
        """
        if not isinstance(path, str) or not path:
            raise KeyError(path)
        current: tuple[ConfigEntry, ...] = self.entries
        entry: ConfigEntry | None = None
        for part in path.split("."):
            entry = next((e for e in current if e.key == part), None)
            if entry is None:
                raise KeyError(path)
            current = entry.children
        if entry is None or entry.is_mapping:
            raise KeyError(path)
        return entry.value


def _parse_scalar(raw: str) -> Scalar:
    if raw == "" or raw in ("null", "~"):
        return None
    if raw == "true":
        return True
    if raw == "false":
        return False
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    if _INT_RE.match(raw):
        return int(raw)
    if _FLOAT_RE.match(raw):
        return float(raw)
    return raw


def _strip_comment(text: str) -> str:
    """Drop a trailing `` #`` comment that is outside quotes."""
    quote = ""
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in (" ", "\t")):
            return text[:i].rstrip()
    return text.rstrip()


def _split_line(line_no: int, raw: str) -> tuple[int, str, str | None]:
    """Return (indent, key, value-or-None) for one significant line."""
    stripped = raw.lstrip(" ")
    indent = len(raw) - len(stripped)
    if stripped.startswith("\t"):
        raise ConfigSyntaxError(line_no, "tabs are not allowed for indentation")
    if indent % 2:
        raise ConfigSyntaxError(line_no, f"indentation of {indent} spaces is not a multiple of 2")
    if stripped.startswith("- ") or stripped == "-":
        raise ConfigSyntaxError(line_no, "sequences are not supported")
    if ":" not in stripped:
        raise ConfigSyntaxError(line_no, "expected 'key: value' or 'key:'")
    key, _, rest = stripped.partition(":")
    key = key.strip()
    if not key or not _KEY_RE.match(key):
        raise ConfigSyntaxError(line_no, f"invalid key {key!r}")
    if rest and not rest.startswith((" ", "\t")):
        raise ConfigSyntaxError(line_no, "a space is required after ':'")
    value = rest.strip()
    if value[:1] in ("[", "{"):
        raise ConfigSyntaxError(line_no, "flow collections are not supported")
    return indent, key, (value if value else None)


_Line = tuple[int, int, str, "str | None"]


def _parse_block(
    lines: list[_Line], pos: int, depth: int
) -> tuple[list[ConfigEntry], int]:
    expected = depth * 2
    entries: list[ConfigEntry] = []
    seen: set[str] = set()
    while pos < len(lines):
        line_no, indent, key, value = lines[pos]
        if indent < expected:
            break
        if indent > expected:
            raise ConfigSyntaxError(line_no, f"unexpected indentation of {indent} spaces")
        if key in seen:
            raise ConfigSyntaxError(line_no, f"duplicate key {key!r}")
        seen.add(key)
        pos += 1
        next_indent = lines[pos][1] if pos < len(lines) else -1
        if value is not None:
            if next_indent > expected:
                raise ConfigSyntaxError(
                    lines[pos][0], "unexpected indentation after a scalar value"
                )
            entries.append(
                ConfigEntry(key, line_no, depth, value=_parse_scalar(value))
            )
        elif next_indent == expected + 2:
            children, pos = _parse_block(lines, pos, depth + 1)
            entries.append(
                ConfigEntry(
                    key,
                    line_no,
                    depth,
                    is_mapping=True,
                    children=tuple(children),
                )
            )
        else:
            if next_indent > expected:
                raise ConfigSyntaxError(
                    lines[pos][0], f"unexpected indentation of {next_indent} spaces"
                )
            entries.append(ConfigEntry(key, line_no, depth, value=None))
    return entries, pos


def parse_config(text: str) -> ConfigDocument:
    """Parse ``text`` into a :class:`ConfigDocument`.

    Empty text (or text with only blanks and comments) yields an empty
    document.  Raises :class:`TypeError` for non-string input and
    :class:`ConfigSyntaxError` for malformed lines, with the 1-based line
    number.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    lines: list[_Line] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        content = _strip_comment(raw)
        if not content.strip():
            continue
        indent, key, value = _split_line(line_no, content)
        lines.append((line_no, indent, key, value))
    entries, _ = _parse_block(lines, 0, 0)
    return ConfigDocument(entries=tuple(entries))
