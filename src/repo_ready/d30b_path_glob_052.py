"""POSIX glob matching for relative repository paths (variant d30b-052).

Patterns are matched against whole relative POSIX paths, one segment at a
time: ``*`` matches any run of characters and ``?`` matches one character,
neither ever crossing ``/``.  Bracket expressions follow POSIX: ``[abc]``,
ranges such as ``[a-z]``, negation with ``[!...]`` or ``[^...]``, a leading
``]`` taken literally, and the classes ``[:alpha:]``, ``[:digit:]``,
``[:alnum:]``, ``[:upper:]``, ``[:lower:]`` and ``[:xdigit:]``.  A backslash
escapes one of ``* ? [ ] !`` outside brackets.  A segment that is exactly
``**`` matches zero or more whole segments, so ``a/**`` matches ``a`` and
everything below it.  Leading dots are not special.

A :class:`GlobRuleSet` is an ordered list of :class:`GlobRule` objects; a rule
written with a leading ``!`` is a negation.  The last rule matching a path
decides whether it is included, and paths no rule matches are excluded.

Paths and patterns are validated strictly: they must be non-empty strings of
at most :data:`MAX_LENGTH` characters, relative, free of backslashes, control
characters, empty segments and ``.`` segments, and ``..`` segments are
rejected as directory traversal.  Every violation raises
:class:`PathGlobError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_LENGTH = 4096

_RECURSIVE = "**"
_ESCAPABLE = frozenset("*?[]!")
_POSIX_CLASSES = {
    "alpha": "a-zA-Z",
    "digit": "0-9",
    "alnum": "a-zA-Z0-9",
    "upper": "A-Z",
    "lower": "a-z",
    "xdigit": "0-9A-Fa-f",
}


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rule lists."""


def _check_text(value: object, kind: str) -> str:
    """Apply the checks shared by paths and patterns and return ``value``."""
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{kind} exceeds {MAX_LENGTH} characters")
    if any(unicodedata.category(char) == "Cc" for char in value):
        raise PathGlobError(f"{kind} contains a control character: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    for segment in value.split("/"):
        if not segment:
            raise PathGlobError(f"{kind} has an empty segment: {value!r}")
        if segment == "..":
            raise PathGlobError(f"{kind} escapes its root via '..': {value!r}")
        if segment == ".":
            raise PathGlobError(f"{kind} has a '.' segment: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a valid relative POSIX path, else raise."""
    _check_text(path, "path")
    if "\\" in path:
        raise PathGlobError(f"path must use '/' separators: {path!r}")
    return path


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]`` to regex."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise PathGlobError(f"unclosed '[' in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if segment.startswith("[:", index):
            end = segment.find(":]", index + 2)
            name = segment[index + 2 : end] if end != -1 else ""
            if name not in _POSIX_CLASSES:
                raise PathGlobError(f"unknown character class in pattern: {pattern!r}")
            items.append(_POSIX_CLASSES[name])
            index = end + 2
            continue
        if char == "\\":
            raise PathGlobError(f"backslash inside brackets in pattern: {pattern!r}")
        if index + 2 < len(segment) and segment[index + 1] == "-" and segment[index + 2] != "]":
            high = segment[index + 2]
            if high == "\\" or high < char:
                raise PathGlobError(f"invalid range {char}-{high} in pattern: {pattern!r}")
            items.append(f"{re.escape(char)}-{re.escape(high)}")
            index += 3
            continue
        items.append(re.escape(char))
        index += 1
    body = "".join(items)
    return (f"[^/{body}]" if negate else f"[{body}]"), index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    """Translate one non-``**`` pattern segment to a regex fragment."""
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_RECURSIVE, index):
                raise PathGlobError(f"'**' must be a whole segment in pattern: {pattern!r}")
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            fragment, index = _translate_bracket(segment, index, pattern)
            parts.append(fragment)
            continue
        elif char == "\\":
            if index + 1 >= len(segment) or segment[index + 1] not in _ESCAPABLE:
                raise PathGlobError(f"invalid escape in pattern: {pattern!r}")
            index += 1
            parts.append(re.escape(segment[index]))
        else:
            parts.append(re.escape(char))
        index += 1
    return "".join(parts)


def compile_pattern(pattern: object) -> re.Pattern[str]:
    """Validate ``pattern`` and compile it to a regex matching ``path + "/"``.

    Each literal segment contributes ``<segment>/`` and each ``**`` segment
    contributes ``(?:[^/]+/)*``, so matching against the path with a trailing
    slash lets ``**`` consume zero or more whole segments anywhere.
    """
    _check_text(pattern, "pattern")
    parts: list[str] = []
    previous = None
    for segment in pattern.split("/"):
        if segment == _RECURSIVE:
            if previous != _RECURSIVE:
                parts.append("(?:[^/]+/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + "/")
        previous = segment
    return re.compile("".join(parts))


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    regex = compile_pattern(pattern)
    return regex.fullmatch(validate_path(path) + "/") is not None


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, de-duplicate and sort paths segment by segment."""
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a string")
    unique = {validate_path(path) for path in paths}
    return tuple(sorted(unique, key=lambda path: tuple(path.split("/"))))


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern, optionally negated, validated at construction."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @classmethod
    def parse(cls, text: object) -> GlobRule:
        """Parse rule text, where a single leading ``!`` marks a negation."""
        _check_text(text, "rule")
        if not text.startswith("!"):
            return cls(text)
        pattern = text[1:]
        if pattern.startswith("!"):
            raise PathGlobError(f"rule has more than one leading '!': {text!r}")
        if not pattern:
            raise PathGlobError("negation rule has no pattern")
        return cls(pattern, negated=True)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern."""
        return self._regex.fullmatch(validate_path(path) + "/") is not None

    def __str__(self) -> str:
        return f"!{self.pattern}" if self.negated else self.pattern


@dataclass(frozen=True)
class MatchDecision:
    """Outcome for one path: whether it is included and the deciding rule."""

    path: str
    included: bool
    rule: GlobRule | None


@dataclass(frozen=True)
class GlobRuleSet:
    """Ordered glob rules where the last matching rule wins."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rules, tuple):
            raise PathGlobError("rules must be a tuple of GlobRule")
        for rule in self.rules:
            if not isinstance(rule, GlobRule):
                raise PathGlobError(f"rules must contain GlobRule, got {type(rule).__name__}")

    @classmethod
    def parse(cls, lines: Iterable[str]) -> GlobRuleSet:
        """Build a rule set from rule texts such as ``["src/**", "!*.tmp"]``."""
        if isinstance(lines, str):
            raise PathGlobError("rules must be an iterable of strings, not a string")
        return cls(tuple(GlobRule.parse(line) for line in lines))

    def decide(self, path: str) -> MatchDecision:
        """Return the decision for ``path`` and the rule that made it."""
        validate_path(path)
        for rule in reversed(self.rules):
            if rule.matches(path):
                return MatchDecision(path, not rule.negated, rule)
        return MatchDecision(path, False, None)

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the included paths, de-duplicated and deterministically sorted."""
        return tuple(path for path in sort_paths(paths) if self.decide(path).included)


def filter_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths selected by ``rules`` (see :class:`GlobRuleSet`)."""
    return GlobRuleSet.parse(rules).filter(paths)
