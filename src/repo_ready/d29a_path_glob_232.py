"""POSIX-style glob matching for repository-relative paths (variant d29a-232).

Patterns and paths are ``/``-separated and relative to the repository root.

* ``*``, ``?`` and ``[...]`` match within a single path segment only.
* A segment that is exactly ``**`` matches zero or more whole segments.
* A pattern prefixed with ``!`` is a negation rule.  Rules are applied in
  order and the last rule that matches a path decides whether it is kept, so
  ``["src/**", "!src/gen/**"]`` keeps ``src/app.py`` but drops
  ``src/gen/x.py``.  A path matched by no positive rule is dropped.

Absolute paths, NUL characters, empty segments, and ``.``/``..`` segments are
rejected so that callers cannot escape the repository root.  Results are
returned sorted and without duplicates.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_SEPARATOR = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_INVALID_SEGMENTS = frozenset({"", ".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A single glob pattern, optionally negated."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError("GlobRule.pattern must be a str")
        if not isinstance(self.negated, bool):
            raise TypeError("GlobRule.negated must be a bool")
        _validate_pattern(self.pattern)


def _validate_relative(value: str, kind: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{kind} must be a str, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{kind} must not contain NUL characters: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    segments = value.split(_SEPARATOR)
    for segment in segments:
        if segment in _INVALID_SEGMENTS:
            raise PathGlobError(
                f"{kind} has an empty, '.', or '..' segment: {value!r}"
            )


def _validate_pattern(pattern: str) -> None:
    _validate_relative(pattern, "pattern")


def _validate_path(path: str) -> None:
    _validate_relative(path, "path")


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return True if ``path`` matches ``pattern`` under POSIX glob rules.

    Both arguments are validated; invalid values raise :class:`PathGlobError`
    (or :class:`TypeError` when not strings).
    """
    _validate_pattern(pattern)
    _validate_path(path)
    return _match_segments(
        tuple(pattern.split(_SEPARATOR)), tuple(path.split(_SEPARATOR))
    )


def parse_rule(text: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be a str, got {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    pattern = text[1:] if negated else text
    return GlobRule(pattern=pattern, negated=negated)


def _coerce_rule(rule: GlobRule | str) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise TypeError(f"rule must be a GlobRule or str, got {type(rule).__name__}")


def is_included(path: str, rules: Sequence[GlobRule | str]) -> bool:
    """Return True if ``path`` is kept by the ordered ``rules``.

    The last matching rule decides; a path matched by no rule is not kept.
    """
    _validate_path(path)
    decision = False
    for raw in rules:
        rule = _coerce_rule(raw)
        if glob_match(rule.pattern, path):
            decision = not rule.negated
    return decision


def match_paths(
    paths: Iterable[str], rules: Sequence[GlobRule | str]
) -> list[str]:
    """Return the sorted, de-duplicated paths kept by the ordered ``rules``.

    Every path is validated before any filtering, so one malformed entry
    raises :class:`PathGlobError` rather than being silently skipped.
    """
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of str, not a single str")
    checked = []
    for path in paths:
        _validate_path(path)
        checked.append(path)
    resolved = [_coerce_rule(rule) for rule in rules]
    return sorted({p for p in checked if is_included(p, resolved)})
