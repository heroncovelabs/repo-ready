"""POSIX-style glob matching for repository paths (variant d28f-132).

Patterns and paths are relative POSIX paths compared one ``/`` segment at a
time.  Within a segment ``*``, ``?`` and ``[...]`` (``[!...]`` negates) behave
as in POSIX ``fnmatch`` and never cross ``/``.  A segment that is exactly
``**`` matches zero or more whole segments.  Following POSIX, a segment that
starts with ``.`` is only matched by a pattern segment that also starts with
``.``; ``**`` never descends into such segments.

A pattern prefixed with ``!`` is a negation rule.  :func:`filter_paths`
applies rules in order and the last matching rule decides: a path is selected
when that rule is positive, and dropped when it is negated or nothing matches.

Absolute paths, backslashes, NUL bytes and ``..`` segments are rejected with
:class:`GlobError`, so no pattern or path can escape the repository root.
Results are de-duplicated and sorted segment by segment for determinism.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated with a leading ``!``."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "pattern", normalize_pattern(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``, treating a leading ``!`` as negation."""
        if not isinstance(text, str):
            raise GlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.pattern.split("/"))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return _match_segments(self.segments, _split(normalize_path(path)))


def _split(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _clean_segments(value: object, kind: str) -> list[str]:
    if not isinstance(value, str):
        raise GlobError(f"{kind} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise GlobError(f"{kind} must not contain NUL bytes: {value!r}")
    if "\\" in value:
        raise GlobError(f"{kind} must use POSIX separators: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{kind} must be relative: {value!r}")
    segments = [segment for segment in value.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise GlobError(f"{kind} must not traverse outside the root: {value!r}")
    if not segments:
        raise GlobError(f"{kind} must name at least one segment: {value!r}")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` without ``.`` or empty segments; reject unsafe paths."""
    return "/".join(_clean_segments(path, "path"))


def _check_brackets(segment: str, pattern: str) -> None:
    # Mirrors fnmatch: "!" right after "[" negates, and a "]" right after
    # the opening (or the "!") is a literal member of the set.
    index = 0
    while index < len(segment):
        if segment[index] != "[":
            index += 1
            continue
        end = index + 1
        if end < len(segment) and segment[end] == "!":
            end += 1
        if end < len(segment) and segment[end] == "]":
            end += 1
        end = segment.find("]", end)
        if end == -1:
            raise GlobError(f"unterminated character class in pattern: {pattern!r}")
        index = end + 1


def normalize_pattern(pattern: str) -> str:
    """Return a validated, normalized glob pattern (without negation)."""
    segments = _clean_segments(pattern, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
        _check_brackets(segment, pattern)
    collapsed: list[str] = []
    for segment in segments:
        if not (segment == _RECURSIVE and collapsed and collapsed[-1] == _RECURSIVE):
            collapsed.append(segment)
    return "/".join(collapsed)


def _match_segment(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


def _match_segments(pattern: tuple[str, ...], names: tuple[str, ...]) -> bool:
    @cache
    def walk(p: int, n: int) -> bool:
        if p == len(pattern):
            return n == len(names)
        if pattern[p] == _RECURSIVE:
            if walk(p + 1, n):
                return True
            return n < len(names) and not names[n].startswith(".") and walk(p, n + 1)
        return n < len(names) and _match_segment(pattern[p], names[n]) and walk(p + 1, n + 1)

    return walk(0, 0)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def _require_iterable(values: Iterable[str], kind: str) -> Iterable[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{kind} must be an iterable of strings")
    return values


def compile_rules(rules: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse rule strings in order; ``!`` prefixes mark negation rules."""
    return tuple(GlobRule.parse(rule) for rule in _require_iterable(rules, "rules"))


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Normalize, de-duplicate and sort paths segment by segment."""
    normalized = {normalize_path(path) for path in _require_iterable(paths, "paths")}
    return tuple(sorted(normalized, key=_split))


def is_selected(path: str, rules: Iterable[GlobRule]) -> bool:
    """Return whether the last rule matching ``path`` is a positive rule."""
    names = _split(normalize_path(path))
    selected = False
    for rule in rules:
        if not isinstance(rule, GlobRule):
            raise GlobError(f"rules must be GlobRule instances, got {type(rule).__name__}")
        if _match_segments(rule.segments, names):
            selected = not rule.negated
    return selected


def filter_paths(paths: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``."""
    compiled = compile_rules(rules)
    return tuple(path for path in sort_paths(paths) if is_selected(path, compiled))
