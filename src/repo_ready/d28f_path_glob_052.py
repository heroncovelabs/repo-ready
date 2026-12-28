"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Paths and patterns are relative POSIX paths matched one segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character and ``[...]`` / ``[!...]`` match a character class.  None of them
  ever cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* As in POSIX ``glob``, a name starting with ``.`` is only matched by a
  segment that itself starts with a literal ``.``; ``*``, ``?``, ``[...]``
  and ``**`` never match hidden names.

A rule list is evaluated gitignore-style: a rule prefixed with ``!`` negates,
and the last rule matching a path decides whether it is selected.  Absolute
paths and ``..`` segments are rejected with :class:`PathGlobError`, and
:func:`select_paths` returns de-duplicated matches in a deterministic,
segment-wise sorted order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_GLOB_CHARS = frozenset("*?[")


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _split(value: object, what: str) -> tuple[str, ...]:
    """Validate a relative POSIX path or pattern and return its segments.

    Empty and ``.`` segments are dropped so ``./a//b/`` becomes ``("a", "b")``.
    """
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathGlobError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{what} must be relative: {value!r}")
    segments = tuple(part for part in value.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathGlobError(f"{what} must not traverse with '..': {value!r}")
    if not segments:
        raise PathGlobError(f"{what} must name at least one segment: {value!r}")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a canonical relative POSIX path.

    Raises :class:`PathGlobError` for non-strings, empty or absolute paths,
    NUL bytes and ``..`` traversal.
    """
    return "/".join(_split(path, "path"))


def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    if not _GLOB_CHARS.intersection(pattern):
        return pattern == name
    return fnmatchcase(name, pattern)


@dataclass(frozen=True)
class GlobPattern:
    """A compiled glob pattern; ``segments`` is derived from ``pattern``."""

    pattern: str
    segments: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        segments = _split(self.pattern, "pattern")
        for segment in segments:
            if _RECURSIVE in segment and segment != _RECURSIVE:
                raise PathGlobError(f"'**' must be a whole segment: {self.pattern!r}")
        object.__setattr__(self, "segments", segments)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` (validated and normalized) matches."""
        return self._matches_parts(_split(path, "path"))

    def _matches_parts(self, parts: tuple[str, ...]) -> bool:
        segments = self.segments

        @lru_cache(maxsize=None)
        def match_from(i: int, j: int) -> bool:
            if i == len(segments):
                return j == len(parts)
            if segments[i] == _RECURSIVE:
                if match_from(i + 1, j):
                    return True
                return j < len(parts) and not parts[j].startswith(".") and match_from(i, j + 1)
            return j < len(parts) and _segment_matches(segments[i], parts[j]) and match_from(i + 1, j + 1)

        return match_from(0, 0)


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that either includes or, when ``negated``, excludes paths."""

    glob: GlobPattern
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.glob, GlobPattern):
            raise PathGlobError("glob must be a GlobPattern")
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``"pattern"`` or ``"!pattern"`` into a rule."""
        if not isinstance(text, str):
            raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
        negated = text.startswith(_NEGATION)
        return cls(GlobPattern(text[1:] if negated else text), negated)


def parse_rules(rules: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every rule in order; an empty iterable yields no rules."""
    if isinstance(rules, str):
        raise PathGlobError("rules must be an iterable of strings, not a single string")
    return tuple(GlobRule.parse(rule) for rule in rules)


def match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern``."""
    return GlobPattern(pattern).matches(path)


def _selected(rules: tuple[GlobRule, ...], parts: tuple[str, ...]) -> bool:
    selected = False
    for rule in rules:
        if rule.glob._matches_parts(parts):
            selected = not rule.negated
    return selected


def is_selected(rules: Iterable[GlobRule], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a non-negated one."""
    checked = tuple(rules)
    for rule in checked:
        if not isinstance(rule, GlobRule):
            raise PathGlobError(f"rules must be GlobRule instances, got {type(rule).__name__}")
    return _selected(checked, _split(path, "path"))


def select_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the normalized ``paths`` selected by ``rules``.

    The result is de-duplicated and sorted segment by segment, so ``a/b``
    sorts before ``a-b`` and the order never depends on input order.
    """
    parsed = parse_rules(rules)
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a single string")
    unique = {_split(path, "path") for path in paths}
    return tuple("/".join(parts) for parts in sorted(unique) if _selected(parsed, parts))
