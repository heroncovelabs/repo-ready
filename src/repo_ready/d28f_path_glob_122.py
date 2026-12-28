"""POSIX glob matching for relative repository paths (variant d28f-122).

Patterns and paths are relative POSIX paths matched one ``/`` segment at a
time.  Within a segment ``*`` matches any run of characters, ``?`` matches one
character and ``[...]`` matches a character class (``[!...]`` negates it);
none of them cross ``/``.  A segment that is exactly ``**`` matches zero or
more whole segments.  As in POSIX shells, a name starting with ``.`` is only
matched by a segment pattern that also starts with a literal ``.``, and
``**`` never matches such hidden segments.

:func:`select_paths` applies an ordered rule list in which a leading ``!``
negates a rule; the last rule that matches a path decides whether it is
selected.  Paths and patterns that are absolute, contain empty, ``.`` or
``..`` segments, backslashes or NUL characters are rejected with
:class:`GlobError`, so no rule can reach outside the tree it is applied to.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One pattern of a rule list; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        _pattern_segments(self.pattern)

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``; a leading ``!`` marks it as negated."""
        if not isinstance(text, str):
            raise GlobError("rule must be a string")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether the pattern matches ``path`` (ignoring negation)."""
        return _match_segments(_pattern_segments(self.pattern), _path_segments(path))


@dataclass(frozen=True)
class GlobMatch:
    """A selected path and the rule that selected it."""

    path: str
    rule: GlobRule


def match_path(pattern: str, path: str) -> bool:
    """Return whether glob ``pattern`` matches the relative POSIX ``path``."""
    return GlobRule(pattern).matches(path)


def select_paths(
    rules: Iterable[str | GlobRule], paths: Iterable[str]
) -> tuple[GlobMatch, ...]:
    """Return the paths selected by ``rules``, sorted by path segments.

    Each path is decided by the last rule matching it: it is selected when
    that rule is not negated.  Duplicate paths are reported once.
    """
    rule_list = _coerce_rules(rules)
    unique_paths = set(_coerce_paths(paths))
    selected: list[GlobMatch] = []
    for path in sorted(unique_paths, key=_sort_key):
        segments = _path_segments(path)
        decision: GlobRule | None = None
        for rule in rule_list:
            if _match_segments(_pattern_segments(rule.pattern), segments):
                decision = rule
        if decision is not None and not decision.negated:
            selected.append(GlobMatch(path, decision))
    return tuple(selected)


def _coerce_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes)):
        raise GlobError("rules must be an iterable of rules, not a single string")
    coerced: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            coerced.append(rule)
        elif isinstance(rule, str):
            coerced.append(GlobRule.parse(rule))
        else:
            raise GlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")
    return tuple(coerced)


def _coerce_paths(paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)):
        raise GlobError("paths must be an iterable of paths, not a single string")
    coerced = tuple(paths)
    for path in coerced:
        _path_segments(path)
    return coerced


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _split(value: object, kind: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise GlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{kind} must not be empty")
    if "\x00" in value or "\\" in value:
        raise GlobError(f"{kind} must not contain NUL or backslash characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{kind} must be relative: {value!r}")
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment in ("", ".", ".."):
            raise GlobError(f"{kind} must not contain empty, '.' or '..' segments: {value!r}")
    return segments


def _pattern_segments(pattern: str) -> tuple[str, ...]:
    segments = _split(pattern, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise GlobError(f"'**' must be a whole segment: {pattern!r}")
    return segments


def _path_segments(path: str) -> tuple[str, ...]:
    return _split(path, "path")


def _match_segment(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def walk(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            if walk(i + 1, j):
                return True
            return j < len(path) and not path[j].startswith(".") and walk(i, j + 1)
        return j < len(path) and _match_segment(pattern[i], path[j]) and walk(i + 1, j + 1)

    return walk(0, 0)
