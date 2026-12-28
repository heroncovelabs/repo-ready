"""POSIX-style glob matching for repository-relative paths.

Patterns and paths are split on ``/`` and matched one segment at a time.
Within a segment ``*``, ``?`` and ``[...]`` follow :mod:`fnmatch` rules and
never cross a ``/``.  A segment that is exactly ``**`` matches zero or more
whole segments.  Absolute paths, ``..`` components and empty patterns are
rejected with :class:`GlobError`.

A rule set is an ordered list of rules.  A rule written with a leading ``!``
is a negation rule.  For each path, the last rule that matches decides: a
positive rule includes the path and a negated rule excludes it.  Paths that
no rule matches are excluded.  :func:`select_paths` returns the included
paths as a sorted, de-duplicated tuple, so the result does not depend on the
order in which the paths were given.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import PurePosixPath, PureWindowsPath

_SEPARATOR = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_CURRENT = "."
_PARENT = ".."


class GlobError(ValueError):
    """Raised for malformed patterns, paths, rules or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A normalized glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "pattern", _normalize_pattern(self.pattern))

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.pattern.split(_SEPARATOR))


def _split(text: str, label: str) -> list[str]:
    if not isinstance(text, str):
        raise GlobError(f"{label} must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise GlobError(f"{label} must be a non-empty string")
    if "\x00" in stripped:
        raise GlobError(f"{label} must not contain NUL characters")
    if (
        stripped.startswith(_SEPARATOR)
        or PurePosixPath(stripped).is_absolute()
        or PureWindowsPath(stripped).drive
    ):
        raise GlobError(f"{label} must be repository-relative: {text!r}")
    parts = [part for part in stripped.split(_SEPARATOR) if part not in ("", _CURRENT)]
    if _PARENT in parts:
        raise GlobError(f"{label} must not escape the repository: {text!r}")
    if not parts:
        raise GlobError(f"{label} has no path segments: {text!r}")
    return parts


def _normalize_pattern(text: str) -> str:
    if isinstance(text, str) and text.strip().startswith(_NEGATION):
        raise GlobError("negation is only valid in rules; use parse_rule")
    parts = _split(text, "pattern")
    for part in parts:
        if _RECURSIVE in part and part != _RECURSIVE:
            raise GlobError(f"'**' must be a whole path segment: {text!r}")
    return _SEPARATOR.join(parts)


def _normalize_path(text: str) -> str:
    return _SEPARATOR.join(_split(text, "path"))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` such as ``"src/**/*.py"`` or ``"!src/gen/**"``."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    body = text.strip()
    negated = body.startswith(_NEGATION)
    if negated:
        body = body[1:]
    return GlobRule(pattern=body, negated=negated)


@lru_cache(maxsize=4096)
def _match(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    if not pattern:
        return not segments
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match(rest, segments[k:]) for k in range(len(segments) + 1))
    if not segments:
        return False
    return fnmatchcase(segments[0], head) and _match(rest, segments[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return whether the glob ``pattern`` matches the whole ``path``."""
    pattern_segments = tuple(_normalize_pattern(pattern).split(_SEPARATOR))
    path_segments = tuple(_normalize_path(path).split(_SEPARATOR))
    return _match(pattern_segments, path_segments)


def select_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` included by the ordered ``rules``.

    Each rule is a pattern string (positive) or a ``"!"``-prefixed string
    (negated), or an already parsed :class:`GlobRule`.  For every path the
    last matching rule decides; paths matched by no rule are excluded.
    """
    if isinstance(rules, str) or isinstance(paths, str):
        raise GlobError("rules and paths must be iterables of strings, not strings")
    try:
        rule_items = list(rules)
        path_items = list(paths)
    except TypeError:
        raise GlobError("rules and paths must be iterables") from None

    parsed: list[GlobRule] = []
    for item in rule_items:
        if isinstance(item, GlobRule):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_rule(item))
        else:
            raise GlobError(f"rule must be a string or GlobRule, got {type(item).__name__}")

    unique_paths = sorted({_normalize_path(path) for path in path_items})
    selected: list[str] = []
    for path in unique_paths:
        segments = tuple(path.split(_SEPARATOR))
        included = False
        for rule in parsed:
            if _match(rule.segments, segments):
                included = not rule.negated
        if included:
            selected.append(path)
    return tuple(selected)
