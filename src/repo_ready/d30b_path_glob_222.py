"""POSIX glob matching for relative paths, with ``**`` and negation rules.

Patterns and paths are relative POSIX paths made of non-empty ``/``-separated
segments.  Within a segment ``*`` matches any run of characters, ``?`` matches
one character and ``[...]`` matches one character from a class (``[!...]`` or
``[^...]`` negates it, ``a-z`` is a range); none of them ever match ``/``.  A
backslash escapes the next character.  A segment that is exactly ``**``
matches zero or more whole segments, except as the final segment, where it
matches one or more (``src/**`` selects everything below ``src`` but not
``src`` itself).  Wildcards also match a leading ``.``.

A rule is a pattern, optionally prefixed with ``!`` to negate it.  A
:class:`GlobMatcher` applies its rules in order and the last matching rule
decides: a path is selected when that rule is not negated, and paths no rule
matches are not selected.  Selected paths are returned de-duplicated and
sorted segment by segment, so results never depend on input order.

Empty segments, absolute paths, ``.``/``..`` segments (path traversal) and
control characters are rejected in both patterns and paths with
:class:`GlobError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

_GLOBSTAR = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern, optionally negated; validated and compiled on creation."""

    pattern: str
    negated: bool = False
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern (ignoring negation)."""
        return self.regex.fullmatch(validate_path(path)) is not None


@dataclass(frozen=True)
class GlobMatcher:
    """An ordered list of rules where the last matching rule wins."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        rules = _as_tuple(self.rules, "rules")
        for rule in rules:
            if not isinstance(rule, GlobRule):
                raise GlobError("rules must contain only GlobRule instances")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_rules(cls, rules: Iterable[str]) -> GlobMatcher:
        """Build a matcher from rule strings such as ``"src/**"`` or ``"!*.tmp"``."""
        return cls(tuple(parse_rule(rule) for rule in _as_tuple(rules, "rules")))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` is selected by the rules."""
        path = validate_path(path)
        selected = False
        for rule in self.rules:
            if rule.regex.fullmatch(path) is not None:
                selected = not rule.negated
        return selected

    def select(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected paths, de-duplicated and sorted segment by segment."""
        candidates = {validate_path(path) for path in _as_tuple(paths, "paths")}
        return tuple(sorted((p for p in candidates if self.matches(p)), key=_sort_key))


def parse_rule(rule: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`.

    Use ``"\\!name"`` to match a path that literally starts with ``!``.
    """
    if not isinstance(rule, str):
        raise GlobError("rule must be a string")
    if rule.startswith(_NEGATION):
        return GlobRule(rule[len(_NEGATION) :], negated=True)
    return GlobRule(rule)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single (non-negated) ``pattern``."""
    return GlobRule(pattern).matches(path)


def select_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Apply rule strings to ``paths``; see :meth:`GlobMatcher.select`."""
    return GlobMatcher.from_rules(rules).select(paths)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    if not isinstance(path, str):
        raise GlobError("path must be a string")
    for segment in _split(path, "path"):
        if segment in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"path must not contain {segment!r} segments: {path!r}")
    return path


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Validate ``pattern`` and compile it to a regex for :meth:`re.Pattern.fullmatch`."""
    if not isinstance(pattern, str):
        raise GlobError("pattern must be a string")
    if pattern.startswith(_NEGATION):
        raise GlobError(f"pattern must not start with '!' (escape it as '\\!'): {pattern!r}")
    segments = _split(pattern, "pattern")
    parts: list[str] = []
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == _GLOBSTAR:
            parts.append("[^/]+(?:/[^/]+)*" if last else "(?:[^/]+/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + ("" if last else "/"))
    return re.compile("".join(parts))


def _split(value: str, label: str) -> list[str]:
    if not value:
        raise GlobError(f"{label} must not be empty")
    if any(unicodedata.category(char) == "Cc" for char in value):
        raise GlobError(f"{label} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    segments = value.split("/")
    if "" in segments:
        raise GlobError(f"{label} must not contain empty segments: {value!r}")
    return segments


def _translate_segment(segment: str, pattern: str) -> str:
    out: list[str] = []
    literal: list[str] = []
    has_wildcard = False
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            char, index = _escaped_char(segment, index, pattern)
            out.append(re.escape(char))
            literal.append(char)
            continue
        if char == "[":
            regex, index = _translate_bracket(segment, index, pattern)
            out.append(regex)
            has_wildcard = True
            continue
        if char == "*":
            if segment.startswith("**", index):
                raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
            out.append("[^/]*")
            has_wildcard = True
        elif char == "?":
            out.append("[^/]")
            has_wildcard = True
        else:
            out.append(re.escape(char))
            literal.append(char)
        index += 1
    if not has_wildcard and "".join(literal) in _TRAVERSAL_SEGMENTS:
        raise GlobError(f"pattern must not contain '.' or '..' segments: {pattern!r}")
    return "".join(out)


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the class opening at ``segment[start]``; return (regex, next index)."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        first = False
        if segment.startswith("[:", index):
            raise GlobError(f"POSIX character classes are not supported: {pattern!r}")
        low, index = _escaped_char(segment, index, pattern)
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _escaped_char(segment, index + 1, pattern)
            if low > high:
                raise GlobError(f"invalid range {low}-{high} in pattern: {pattern!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    if index >= len(segment):
        raise GlobError(f"unterminated '[' in pattern: {pattern!r}")
    body = "".join(items)
    return (f"[^/{body}]" if negated else f"[{body}]"), index + 1


def _escaped_char(segment: str, index: int, pattern: str) -> tuple[str, int]:
    """Read one possibly backslash-escaped character; return (char, next index)."""
    if segment[index] != "\\":
        return segment[index], index + 1
    if index + 1 == len(segment):
        raise GlobError(f"dangling escape in pattern: {pattern!r}")
    return segment[index + 1], index + 2


def _as_tuple(values: object, label: str) -> tuple:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{label} must be an iterable of values, not a single string")
    try:
        return tuple(values)  # type: ignore[call-overload]
    except TypeError:
        raise GlobError(f"{label} must be iterable") from None


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))
