"""POSIX glob matching for relative paths with ``**`` and negation rules.

Patterns and paths are relative POSIX strings split on ``/``.  Within one
segment, ``*`` matches any run of characters, ``?`` matches one character,
``[...]`` is a bracket expression (``[!...]`` negates it, ``a-z`` is a range)
and ``\\`` escapes the next character.  None of these ever cross ``/``.  A
segment that is exactly ``**`` matches zero or more whole segments, so
``a/**`` matches ``a`` itself as well as everything below it.

Following POSIX, a leading ``.`` in a path segment is only matched by a
literal ``.`` in the pattern: wildcards, bracket expressions and ``**`` never
match hidden names.

:func:`select_paths` applies an ordered rule list where a rule prefixed with
``!`` excludes paths; the last matching rule decides.  Results are
de-duplicated and sorted segment by segment, so they are deterministic.

Absolute paths, empty segments, ``.``/``..`` segments (traversal), backslashes
in paths and control characters are rejected with :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class _Segment:
    """One compiled non-recursive pattern segment."""

    regex: re.Pattern[str]
    wildcard_first: bool

    def matches(self, name: str) -> bool:
        if self.wildcard_first and name.startswith("."):
            return False
        return self.regex.fullmatch(name) is not None


@dataclass(frozen=True)
class GlobPattern:
    """A validated, compiled glob pattern; build it with :func:`compile_pattern`."""

    pattern: str
    _segments: tuple[_Segment | None, ...] = field(repr=False, compare=False)

    def matches(self, path: str) -> bool:
        """Return whether the relative POSIX ``path`` matches this pattern."""
        names = tuple(validate_path(path).split("/"))
        segments = self._segments

        @lru_cache(maxsize=None)
        def match_from(i: int, j: int) -> bool:
            if i == len(segments):
                return j == len(names)
            segment = segments[i]
            if segment is None:
                if match_from(i + 1, j):
                    return True
                return j < len(names) and not names[j].startswith(".") and match_from(i, j + 1)
            return j < len(names) and segment.matches(names[j]) and match_from(i + 1, j + 1)

        return match_from(0, 0)


@dataclass(frozen=True)
class GlobRule:
    """A pattern that includes matching paths, or excludes them when ``negated``."""

    pattern: GlobPattern
    negated: bool = False


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} {value!r} contains a control character")
    if value.startswith("/"):
        raise GlobError(f"{label} {value!r} must be relative")
    for segment in value.split("/"):
        if not segment:
            raise GlobError(f"{label} {value!r} contains an empty segment")
        if segment in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"{label} {value!r} contains a traversal segment {segment!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    text = _check_text(path, "path")
    if "\\" in text:
        raise GlobError(f"path {text!r} must use '/' as separator, not '\\'")
    return text


def _parse_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opening at ``start``; return (regex, end)."""
    i = start + 1
    negate = i < len(segment) and segment[i] == "!"
    if negate:
        i += 1
    items: list[str] = []
    first = True
    while True:
        if i >= len(segment):
            raise GlobError(f"pattern {pattern!r} has an unterminated bracket expression")
        char = segment[i]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            i += 1
            if i >= len(segment):
                raise GlobError(f"pattern {pattern!r} ends with a dangling escape")
            char = segment[i]
        i += 1
        if i + 1 < len(segment) and segment[i] == "-" and segment[i + 1] != "]":
            high = segment[i + 1]
            i += 2
            if high == "\\":
                if i >= len(segment):
                    raise GlobError(f"pattern {pattern!r} ends with a dangling escape")
                high = segment[i]
                i += 1
            if high < char:
                raise GlobError(f"pattern {pattern!r} has a reversed range {char}-{high}")
            items.append(f"{re.escape(char)}-{re.escape(high)}")
        else:
            items.append(re.escape(char))
    return f"[{'^' if negate else ''}{''.join(items)}]", i + 1


def _compile_segment(segment: str, pattern: str) -> _Segment:
    if _RECURSIVE in segment:
        raise GlobError(f"pattern {pattern!r}: '**' must be a whole path segment")
    parts: list[str] = []
    wildcard_first = segment[0] in "*?["
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            parts.append(".*")
            i += 1
        elif char == "?":
            parts.append(".")
            i += 1
        elif char == "[":
            regex, i = _parse_bracket(segment, i, pattern)
            parts.append(regex)
        elif char == "\\":
            if i + 1 >= len(segment):
                raise GlobError(f"pattern {pattern!r} ends with a dangling escape")
            parts.append(re.escape(segment[i + 1]))
            i += 2
        else:
            parts.append(re.escape(char))
            i += 1
    return _Segment(re.compile("".join(parts), re.DOTALL), wildcard_first)


def compile_pattern(pattern: object) -> GlobPattern:
    """Validate and compile a glob ``pattern``; raise :class:`GlobError` if malformed."""
    text = _check_text(pattern, "pattern")
    segments = tuple(
        None if segment == _RECURSIVE else _compile_segment(segment, text)
        for segment in text.split("/")
    )
    return GlobPattern(text, segments)


def parse_rule(rule: object) -> GlobRule:
    """Parse a rule string; a leading ``!`` makes it an exclusion."""
    if not isinstance(rule, str):
        raise GlobError(f"rule must be a string, got {type(rule).__name__}")
    if rule.startswith(_NEGATION):
        return GlobRule(compile_pattern(rule[1:]), negated=True)
    return GlobRule(compile_pattern(rule))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return compile_pattern(pattern).matches(path)


def _as_sequence(values: object, label: str) -> tuple[object, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{label} must be an iterable of strings")
    return tuple(values)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, de-duplicate and sort ``paths`` segment by segment."""
    unique = {validate_path(path) for path in _as_sequence(paths, "paths")}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def select_paths(paths: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths selected by the ordered ``rules``.

    A path is selected when the last rule matching it is not negated; paths no
    rule matches are left out.
    """
    parsed = tuple(parse_rule(rule) for rule in _as_sequence(rules, "rules"))
    selected = []
    for path in sort_paths(paths):
        included = False
        for rule in parsed:
            if rule.pattern.matches(path):
                included = not rule.negated
        if included:
            selected.append(path)
    return tuple(selected)
