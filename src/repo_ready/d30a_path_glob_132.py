"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and paths are plain ``str`` values using ``/`` as the separator.

Pattern syntax
    * ``*`` matches any run of characters inside one path segment.
    * ``?`` matches exactly one character inside one segment.
    * ``[...]`` / ``[!...]`` match one character from (or not from) a set.
    * A segment that is exactly ``**`` matches zero or more whole segments.
      ``a/**`` therefore matches ``a``, ``a/x`` and ``a/x/y``.
    * A leading ``!`` marks a negated rule (see :func:`select_paths`).

Paths
    Paths are relative, ``/``-separated and normalized: they must not be
    empty, absolute, contain empty, ``.`` or ``..`` segments, backslashes or
    NUL characters.  Malformed paths raise :class:`PathGlobError` instead of
    being silently skipped.

Selection
    :func:`select_paths` applies rules in order, gitignore style: a path is
    selected when the *last* rule that matches it is a positive rule.  The
    result is a sorted list of unique paths, so output never depends on input
    order.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Union

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "normalize_path",
    "parse_rule",
    "select_paths",
]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    return value


def _check_common(text: str, what: str) -> None:
    if not text:
        raise PathGlobError(f"{what} must not be empty")
    if any(ch in _FORBIDDEN_CHARS for ch in text):
        raise PathGlobError(f"{what} {text!r} contains a backslash or NUL character")
    if text.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} {text!r} must be relative, not absolute")


def _validate_segments(text: str, what: str) -> tuple[str, ...]:
    segments = tuple(text.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} {text!r} contains an empty segment")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} {text!r} contains a {segment!r} segment")
    return segments


def _validate_pattern(pattern: str) -> None:
    _check_common(pattern, "pattern")
    if pattern.startswith(_NEGATION):
        raise PathGlobError(f"pattern {pattern!r} must not start with '!'; use parse_rule for negation")
    _validate_segments(pattern, "pattern")


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern plus whether it is a negated (``!``) rule."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _validate_pattern(_check_text(self.pattern, "pattern"))
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be a bool, got {type(self.negated).__name__}")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`, honouring a leading ``!``."""
    _check_text(text, "rule")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobRule(pattern=body, negated=negated)


def normalize_path(path: str) -> str:
    """Validate a relative ``/``-separated path and return it unchanged.

    Raises :class:`PathGlobError` for empty, absolute, traversal (``..``),
    ``.``, empty-segment, backslash or NUL-containing paths.
    """
    _check_text(path, "path")
    _check_common(path, "path")
    _validate_segments(path, "path")
    return path


def _segment_match(pattern_segments: Sequence[str], path_segments: Sequence[str]) -> bool:
    """Dynamic programme over (pattern index, path index); no exponential backtracking."""
    n_path = len(path_segments)
    # reachable[j] == True when pattern prefix consumed so far can match path[:j].
    reachable = [False] * (n_path + 1)
    reachable[0] = True
    for pat in pattern_segments:
        nxt = [False] * (n_path + 1)
        if pat == _RECURSIVE:
            # Zero or more segments: once reachable, every later index is reachable.
            seen = False
            for j in range(n_path + 1):
                seen = seen or reachable[j]
                nxt[j] = seen
        else:
            for j in range(n_path):
                if reachable[j] and fnmatchcase(path_segments[j], pat):
                    nxt[j + 1] = True
        reachable = nxt
    return reachable[n_path]


def match_path(pattern: str, path: str) -> bool:
    """Return True when the (non-negated) ``pattern`` matches the normalized ``path``."""
    _check_text(pattern, "pattern")
    _validate_pattern(pattern)
    normalize_path(path)
    return _segment_match(pattern.split(_SEPARATOR), path.split(_SEPARATOR))


RuleLike = Union[str, GlobRule]


def _as_rule(item: object) -> GlobRule:
    if isinstance(item, GlobRule):
        return item
    if isinstance(item, str):
        return parse_rule(item)
    raise TypeError(f"rule must be a str or GlobRule, got {type(item).__name__}")


def select_paths(rules: Sequence[RuleLike], paths: Iterable[str]) -> list[str]:
    """Return the sorted, unique paths selected by ``rules``.

    Rules are applied in order; the last rule matching a path decides.  A path
    matched by no rule is not selected, and a path whose last matching rule is
    negated (``!pattern``) is dropped.  Every path is validated with
    :func:`normalize_path`, even when no rule would match it.
    """
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise TypeError("rules must be a sequence of str or GlobRule, not a single string")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str, not a single string")
    parsed = [_as_rule(rule) for rule in rules]
    selected: set[str] = set()
    for raw in paths:
        path = normalize_path(raw)
        segments = path.split(_SEPARATOR)
        decision = False
        for rule in parsed:
            if _segment_match(rule.pattern.split(_SEPARATOR), segments):
                decision = not rule.negated
        if decision:
            selected.add(path)
    return sorted(selected)
