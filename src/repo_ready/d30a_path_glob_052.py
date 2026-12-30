"""POSIX-style path globbing with ``**``, negation rules and traversal rejection.

Patterns and paths are relative, ``/``-separated strings.

* ``*``, ``?`` and ``[...]`` match within a single path segment and never
  cross ``/``.  Wildcards do not match a leading ``.`` in a segment unless the
  pattern segment itself starts with ``.`` (POSIX dotglob-off behaviour).
* A segment that is exactly ``**`` matches zero or more path segments.  Such a
  segment never consumes a hidden (``.``-prefixed) segment unless the pattern
  names it explicitly.  ``**`` elsewhere behaves like ``*``.
* A rule written as ``!pattern`` is a negation.  Rules are applied in order and
  the last rule that matches a path decides whether it is kept, so a later
  positive rule can re-include a path excluded earlier.  A path matched by no
  rule is not kept.

Unsafe input is rejected with :class:`PathGlobError`: absolute paths, empty
segments, ``.`` and ``..`` segments (traversal) and NUL characters.  Wrong
types raise :class:`TypeError`.

The module depends only on the standard library.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "path_glob",
]

_SEP = "/"
_NEGATION = "!"
_RECURSIVE = "**"


class PathGlobError(ValueError):
    """Raised when a pattern, rule or path is malformed or unsafe."""


@dataclass(frozen=True)
class GlobRule:
    """One pattern together with whether it includes or excludes matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if type(self.negated) is not bool:
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        _validate_pattern(self.pattern)


def _check_text(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    if "\x00" in value:
        raise PathGlobError(f"{name} must not contain NUL characters: {value!r}")
    return value


def _validate_pattern(pattern: str) -> None:
    _check_text(pattern, "pattern")
    if pattern == "":
        raise PathGlobError("pattern must not be empty")
    if pattern.startswith(_SEP):
        raise PathGlobError(f"pattern must be relative: {pattern!r}")
    for segment in pattern.split(_SEP):
        if segment == "":
            raise PathGlobError(f"pattern has an empty segment: {pattern!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"pattern must not contain {segment!r} segments: {pattern!r}")


def _validate_path(path: str) -> None:
    _check_text(path, "path")
    if path == "":
        raise PathGlobError("path must not be empty")
    if path.startswith(_SEP):
        raise PathGlobError(f"path must be relative: {path!r}")
    for segment in path.split(_SEP):
        if segment == "":
            raise PathGlobError(f"path has an empty segment: {path!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"path traversal rejected: {path!r}")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    _check_text(text, "rule")
    if text.startswith(_NEGATION):
        return GlobRule(pattern=text[1:], negated=True)
    return GlobRule(pattern=text, negated=False)


def _segment_matches(pattern_segment: str, path_segment: str) -> bool:
    if path_segment.startswith(".") and not pattern_segment.startswith("."):
        return False
    return fnmatchcase(path_segment, pattern_segment)


def match_path(pattern: str, path: str) -> bool:
    """Return True when ``path`` matches ``pattern`` (no negation handling)."""
    _validate_pattern(pattern)
    _validate_path(path)
    pat = pattern.split(_SEP)
    segs = path.split(_SEP)
    memo: dict[tuple[int, int], bool] = {}

    def solve(pi: int, si: int) -> bool:
        key = (pi, si)
        if key in memo:
            return memo[key]
        if pi == len(pat):
            result = si == len(segs)
        elif pat[pi] == _RECURSIVE:
            result = solve(pi + 1, si)
            k = si
            while not result and k < len(segs) and not segs[k].startswith("."):
                k += 1
                result = solve(pi + 1, k)
        elif si < len(segs) and _segment_matches(pat[pi], segs[si]):
            result = solve(pi + 1, si + 1)
        else:
            result = False
        memo[key] = result
        return result

    return solve(0, 0)


def _check_rules(rules: object) -> Sequence[GlobRule]:
    if not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    checked: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            checked.append(rule)
        elif type(rule) is str:
            checked.append(parse_rule(rule))
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(rule).__name__}")
    return checked


def path_glob(rules: Sequence[str | GlobRule], paths: Sequence[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` kept by ``rules``.

    ``rules`` is a list or tuple whose items are ``str`` (``!`` negates) or
    :class:`GlobRule`.  The last matching rule decides whether a path is kept.
    Empty ``rules`` or ``paths`` yield an empty tuple.  Output order is plain
    code-point order, so the result is deterministic.
    """
    checked_rules = _check_rules(rules)
    if not isinstance(paths, (list, tuple)):
        raise TypeError(f"paths must be a list or tuple, not {type(paths).__name__}")
    for path in paths:
        if type(path) is not str:
            raise TypeError(f"path must be str, not {type(path).__name__}")
        _validate_path(path)

    kept: set[str] = set()
    for path in paths:
        decision = False
        for rule in checked_rules:
            if match_path(rule.pattern, path):
                decision = not rule.negated
        if decision:
            kept.add(path)
    return tuple(sorted(kept))
