"""POSIX glob matching for repository-relative paths (variant d28f-082).

Patterns are matched one path segment at a time: ``*``, ``?`` and ``[...]``
never cross ``/``, and a segment that is exactly ``**`` matches zero or more
segments.  A pattern prefixed with ``!`` is a negation rule.  When a list of
rules is applied to a path the last matching rule wins, so later negations
exclude paths that earlier rules selected (and later positive rules can
re-include them).  A path matched by no rule is not selected.

Paths and patterns must be relative POSIX paths; absolute paths, empty
segments, ``.`` and ``..`` segments (traversal), backslashes and NUL bytes are
rejected with :class:`PathGlobError`.  :func:`filter_paths` returns matches
de-duplicated and sorted segment by segment, so results are deterministic
regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed patterns or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A parsed glob pattern; ``negated`` rules exclude the paths they match."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        segments = _split(self.pattern, "pattern")
        for segment in segments:
            if _RECURSIVE in segment and segment != _RECURSIVE:
                raise PathGlobError(f"'**' must be a whole path segment: {self.pattern!r}")

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.pattern.split("/"))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return _match_segments(self.segments, _split(path, "path"))


def _split(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise PathGlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{label} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{label} must not contain NUL bytes")
    if "\\" in value:
        raise PathGlobError(f"{label} must use '/' separators: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{label} must be relative: {value!r}")
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{label} must not contain empty segments: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{label} must not contain '.' or '..' segments: {value!r}")
    return segments


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise PathGlobError(f"pattern must be a string, got {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def compile_rules(patterns: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every pattern in order; a bare string is rejected as ambiguous."""
    if isinstance(patterns, (str, bytes)):
        raise PathGlobError("patterns must be an iterable of strings, not a single string")
    return tuple(parse_rule(text) for text in patterns)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    rule = parse_rule(pattern)
    if rule.negated:
        raise PathGlobError("match_path does not accept negated patterns; use is_selected")
    return rule.matches(path)


def is_selected(rules: Iterable[GlobRule], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a positive rule."""
    segments = _split(path, "path")
    selected = False
    for rule in rules:
        if not isinstance(rule, GlobRule):
            raise PathGlobError(f"rules must be GlobRule instances, got {type(rule).__name__}")
        if _match_segments(rule.segments, segments):
            selected = not rule.negated
    return selected


def sort_key(path: str) -> tuple[str, ...]:
    """Deterministic ordering key: compare paths segment by segment."""
    return _split(path, "path")


def filter_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the selected ``paths``, de-duplicated and sorted by :func:`sort_key`."""
    rules = compile_rules(patterns)
    if isinstance(paths, (str, bytes)):
        raise PathGlobError("paths must be an iterable of strings, not a single string")
    unique = {path for path in paths if is_selected(rules, path)}
    return tuple(sorted(unique, key=sort_key))


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            return any(match(i + 1, k) for k in range(j, len(path) + 1))
        return j < len(path) and fnmatchcase(path[j], pattern[i]) and match(i + 1, j + 1)

    return match(0, 0)
