"""POSIX-style glob matching for repository-relative paths.

Patterns and paths are ``/``-separated, relative, and free of ``..``, ``.``
and empty segments.  Within a segment ``*``, ``?`` and ``[...]`` follow
:func:`fnmatch.fnmatchcase` and never cross ``/``; a segment that is exactly
``**`` matches zero or more path segments.

A rule written as ``!pattern`` is a negation.  :func:`match_paths` applies the
rules in order and the last rule that matches a path decides whether it is
selected, so a later positive rule can re-include a path excluded earlier.
Results are unique and sorted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError(
                f"negated must be bool, got {type(self.negated).__name__}"
            )
        _split(self.pattern, "pattern")

    def matches(self, path: str) -> bool:
        """Return True if ``path`` matches this rule's pattern."""
        return glob_match(self.pattern, path)


def _split(value: object, what: str) -> tuple[str, ...]:
    """Validate a relative POSIX path or pattern and split it into segments."""
    if not isinstance(value, str):
        raise GlobError(f"{what} must be str, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative, got {value!r}")
    parts = tuple(value.split("/"))
    if ".." in parts:
        raise GlobError(f"{what} must not contain '..' segments: {value!r}")
    if any(part in ("", ".") for part in parts):
        raise GlobError(f"{what} has empty or '.' segments: {value!r}")
    return parts


@lru_cache(maxsize=4096)
def _match_parts(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == _RECURSIVE:
        return any(
            _match_parts(pattern[1:], path[i:]) for i in range(len(path) + 1)
        )
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_parts(pattern[1:], path[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return True if the relative ``path`` matches the glob ``pattern``."""
    return _match_parts(_split(pattern, "pattern"), _split(path, "path"))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be str, got {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    pattern = text[len(_NEGATION):] if negated else text
    return GlobRule(pattern=pattern, negated=negated)


def match_paths(
    rules: Iterable[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by the ordered ``rules``.

    A path is selected when the last rule matching it is positive.  Paths
    matching no rule are not selected.
    """
    if isinstance(rules, str) or isinstance(paths, str):
        raise GlobError("rules and paths must be iterables of str, not str")
    parsed = tuple(
        rule if isinstance(rule, GlobRule) else parse_rule(rule)
        for rule in rules
    )
    selected: list[str] = []
    for path in sorted(set(_checked_paths(paths))):
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)


def _checked_paths(paths: Iterable[str]) -> list[str]:
    checked = []
    for path in paths:
        _split(path, "path")
        checked.append(path)
    return checked
