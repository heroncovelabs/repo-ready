"""POSIX-style path glob matching with ``**``, negation rules and traversal rejection.

Patterns and paths are relative, ``/``-separated strings.  Within a pattern:

* ``*`` matches any run of characters inside one path segment,
* ``?`` matches exactly one character inside one path segment,
* ``[...]`` matches one character from a class (``[!...]`` / ``[^...]`` negate it,
  ``a-z`` denotes a range),
* ``\\`` escapes the next character,
* ``**`` as a whole segment matches zero or more path segments.

Following POSIX, a leading ``.`` in a path segment is never matched by a wildcard
(``*``, ``?``, a bracket class or ``**``); it must be spelled out literally.

A rule prefixed with ``!`` is a negation.  When filtering, the last rule that
matches a path decides whether it is selected, as in ``.gitignore`` files.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "GlobError",
    "GlobRule",
    "compile_rules",
    "filter_paths",
    "match_path",
    "sort_paths",
    "validate_path",
]

_FORBIDDEN_CHARS = ("\x00", "\n", "\r")
_GLOBSTAR = "**"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if any(ch in value for ch in _FORBIDDEN_CHARS):
        raise GlobError(f"{label} must not contain NUL or line-break characters")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    return value


def _split_segments(value: str, label: str) -> tuple[str, ...]:
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment == "":
            raise GlobError(f"{label} must not contain empty segments: {value!r}")
        if segment == "..":
            raise GlobError(f"{label} must not traverse to a parent directory: {value!r}")
        if segment == ".":
            raise GlobError(f"{label} must not contain '.' segments: {value!r}")
    return segments


def _path_segments(path: object) -> tuple[str, ...]:
    text = _check_text(path, "path")
    if "\\" in text:
        raise GlobError(f"path must not contain backslashes: {text!r}")
    return _split_segments(text, "path")


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative path, else raise ``GlobError``."""
    _path_segments(path)
    return path


def _read_char(segment: str, index: int, pattern: str) -> tuple[str, int]:
    """Read one possibly backslash-escaped character starting at ``index``."""
    if segment[index] == "\\":
        if index + 1 >= len(segment):
            raise GlobError(f"pattern has a dangling escape: {pattern!r}")
        return segment[index + 1], index + 2
    return segment[index], index + 1


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket class opening at ``start``; return regex and next index."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise GlobError(f"pattern has an unterminated bracket class: {pattern!r}")
        if segment[index] == "]" and items:
            break
        low, index = _read_char(segment, index, pattern)
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _read_char(segment, index + 1, pattern)
            if low > high:
                raise GlobError(f"pattern has a reversed range {low}-{high}: {pattern!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    return "[" + ("^" if negate else "") + "".join(items) + "]", index + 1


def _compile_segment(segment: str, pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_GLOBSTAR, index):
                raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
            parts.append(".*")
            index += 1
        elif char == "?":
            parts.append(".")
            index += 1
        elif char == "[":
            regex, index = _translate_bracket(segment, index, pattern)
            parts.append(regex)
        else:
            literal, index = _read_char(segment, index, pattern)
            parts.append(re.escape(literal))
    regex = "".join(parts)
    if segment[0] in "*?[":
        regex = r"(?!\.)" + regex
    return re.compile(regex, re.DOTALL)


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated."""

    pattern: str
    negated: bool = False
    _segments: tuple[re.Pattern[str] | None, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        text = _check_text(self.pattern, "pattern")
        if type(self.negated) is not bool:
            raise GlobError("negated must be a bool")
        if text.endswith("/"):
            raise GlobError(f"pattern must not end with '/': {text!r}")
        compiled = tuple(
            None if segment == _GLOBSTAR else _compile_segment(segment, text)
            for segment in _split_segments(text, "pattern")
        )
        object.__setattr__(self, "_segments", compiled)

    @classmethod
    def parse(cls, rule: str) -> GlobRule:
        """Parse a rule line; a leading ``!`` marks a negation."""
        text = _check_text(rule, "rule")
        if text.startswith("!"):
            return cls(text[1:], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        names = _path_segments(path)
        segments = self._segments

        @functools.cache
        def walk(p: int, s: int) -> bool:
            if p == len(segments):
                return s == len(names)
            segment = segments[p]
            if segment is None:
                if walk(p + 1, s):
                    return True
                return s < len(names) and not names[s].startswith(".") and walk(p, s + 1)
            return s < len(names) and segment.fullmatch(names[s]) is not None and walk(p + 1, s + 1)

        return walk(0, 0)


def _iter_strings(values: object, label: str) -> Iterable[str]:
    """Reject non-collections; each member is validated by its consumer."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{label} must be an iterable of strings")
    return values


def compile_rules(rules: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every rule line, preserving order."""
    return tuple(GlobRule.parse(rule) for rule in _iter_strings(rules, "rules"))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, de-duplicate and sort paths segment by segment."""
    unique = {validate_path(path) for path in _iter_strings(paths, "paths")}
    return tuple(sorted(unique, key=_sort_key))


def filter_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    The last rule matching a path wins: a positive rule selects it, a negated
    rule excludes it.  Paths matched by no rule are excluded.
    """
    compiled = compile_rules(rules)
    selected = []
    for path in sort_paths(paths):
        verdict = False
        for rule in compiled:
            if rule.matches(path):
                verdict = not rule.negated
        if verdict:
            selected.append(path)
    return tuple(selected)
