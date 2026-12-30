"""POSIX glob matching for relative repository paths (variant d30a-082).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` exactly one;
* ``[...]`` is a bracket expression (``[!...]`` or ``[^...]`` negates it,
  ``a-z`` is a range, a leading ``]`` is literal);
* ``\\`` escapes the next character;
* a segment that is exactly ``**`` matches zero or more whole segments, or one
  or more when it is the last segment (``src/**`` matches files inside ``src``
  but not ``src`` itself).

As in POSIX ``glob(3)``, a wildcard never matches the leading ``.`` of a
segment, so hidden names must be spelled out (``.github/**``).

A rule prefixed with ``!`` is a negation.  :class:`GlobRuleSet` applies its
rules in order and the last matching rule wins: a path is selected when that
rule is positive.  Selected paths are de-duplicated and sorted segment by
segment so results are deterministic.

Patterns and paths must be relative, non-empty and free of empty, ``.`` and
``..`` segments and of control characters; anything else raises
:class:`PathGlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ANY_SEGMENT = r"(?!\.)[^/]+"
_NO_LEADING_DOT = r"(?!\.)"


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_relative(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise PathGlobError(f"{kind} {value!r} contains control characters")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} {value!r} must be relative")
    for segment in value.split("/"):
        if not segment:
            raise PathGlobError(f"{kind} {value!r} contains an empty segment")
        if segment in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"{kind} {value!r} contains a traversal segment")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    return _check_relative(path, "path")


def path_sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment (``a/b`` before ``a-b``)."""
    return tuple(path.split("/"))


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opening at ``start``; return (regex, end)."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise PathGlobError(f"pattern {pattern!r} has an unclosed '['")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if char == "[" and segment.startswith("[:", index):
            raise PathGlobError(f"pattern {pattern!r} uses an unsupported character class")
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise PathGlobError(f"pattern {pattern!r} ends with a dangling escape")
            char = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            end = segment[index + 1]
            if end == "\\":
                if index + 2 >= len(segment):
                    raise PathGlobError(f"pattern {pattern!r} ends with a dangling escape")
                end = segment[index + 2]
                index += 1
            if end < char:
                raise PathGlobError(f"pattern {pattern!r} has a reversed range {char}-{end}")
            members.append(f"{re.escape(char)}-{re.escape(end)}")
            index += 2
        else:
            members.append(re.escape(char))
    body = "".join(members)
    regex = f"[^/{body}]" if negated else f"(?!/)[{body}]"
    return regex, index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    if _RECURSIVE in segment:
        raise PathGlobError(f"pattern {pattern!r} uses '**' inside a segment")
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _translate_bracket(segment, index, pattern)
            parts.append(regex)
        elif char == "\\":
            if index + 1 >= len(segment):
                raise PathGlobError(f"pattern {pattern!r} ends with a dangling escape")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    if segment[0] in "*?[":
        parts.insert(0, _NO_LEADING_DOT)
    return "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` into a regex for use with ``fullmatch``."""
    _check_relative(pattern, "pattern")
    segments: list[str] = []
    for segment in pattern.split("/"):
        if not (segment == _RECURSIVE and segments and segments[-1] == _RECURSIVE):
            segments.append(segment)
    parts: list[str] = []
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment == _RECURSIVE:
            parts.append(f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*" if last else f"(?:{_ANY_SEGMENT}/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + ("" if last else "/"))
    return re.compile("".join(parts))


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern, optionally negated; validated at construction."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @classmethod
    def parse(cls, text: object) -> GlobRule:
        """Parse ``pattern`` or ``!pattern`` into a rule."""
        if not isinstance(text, str):
            raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            if len(text) == 1:
                raise PathGlobError("negation rule '!' has no pattern")
            return cls(text[1:], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern (ignoring negation)."""
        return self._regex.fullmatch(validate_path(path)) is not None


@dataclass(frozen=True)
class GlobRuleSet:
    """Ordered glob rules where the last matching rule decides selection."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rules, tuple):
            raise PathGlobError("rules must be a tuple of GlobRule")
        for rule in self.rules:
            if not isinstance(rule, GlobRule):
                raise PathGlobError(f"rules must contain GlobRule, got {type(rule).__name__}")

    @classmethod
    def parse(cls, rules: Iterable[str]) -> GlobRuleSet:
        """Build a rule set from rule strings such as ``["src/**", "!*.pyc"]``."""
        if isinstance(rules, (str, bytes)):
            raise PathGlobError("rules must be an iterable of strings, not a single string")
        return cls(tuple(GlobRule.parse(rule) for rule in rules))

    def selects(self, path: str) -> bool:
        """Return whether the last rule matching ``path`` is a positive rule."""
        validate_path(path)
        for rule in reversed(self.rules):
            if rule.matches(path):
                return not rule.negated
        return False

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected ``paths``, de-duplicated and deterministically sorted."""
        if isinstance(paths, (str, bytes)):
            raise PathGlobError("paths must be an iterable of strings, not a single string")
        candidates = {validate_path(path) for path in paths}
        return tuple(sorted((p for p in candidates if self.selects(p)), key=path_sort_key))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def filter_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Apply rule strings (``!`` negates) to ``paths`` and return sorted matches."""
    return GlobRuleSet.parse(rules).filter(paths)
