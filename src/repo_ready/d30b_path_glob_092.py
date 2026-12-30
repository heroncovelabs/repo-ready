"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

A pattern is a relative POSIX path whose segments may use ``*``, ``?`` and
``[...]`` (these never cross ``/``).  A segment that is exactly ``**`` matches
zero or more path segments.  Patterns and paths must match a whole path; a
pattern ``src`` does not match ``src/a.py``.

Rules are applied in order, gitignore-style: a positive rule adds every path
it matches, a negated rule (written ``!pattern``) removes every path it
matches.  :func:`select_paths` returns the surviving paths sorted by code point.

Inputs are validated strictly.  Absolute paths, empty or ``.``/``..``
segments, backslashes, NUL characters and non-string values raise
:class:`PathGlobError`; the module uses only the standard library.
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
    "parse_rule",
    "select_paths",
]

_SEPARATOR = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


@dataclass(frozen=True)
class GlobRule:
    """One pattern plus whether it adds (``negated=False``) or removes paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise PathGlobError(f"pattern must be str, got {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise PathGlobError(f"negated must be bool, got {type(self.negated).__name__}")
        _validate_pattern(self.pattern)


RuleLike = Union[GlobRule, str]


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be str, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if any(ch in _FORBIDDEN_CHARS for ch in value):
        raise PathGlobError(f"{what} contains a backslash or NUL character: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative, got {value!r}")
    return value


def _split_segments(value: str, what: str) -> tuple[str, ...]:
    segments = tuple(value.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} has a '{segment}' segment: {value!r}")
    return segments


def _validate_pattern(pattern: object) -> tuple[str, ...]:
    text = _check_text(pattern, "pattern")
    segments = _split_segments(text, "pattern")
    for segment in segments:
        if segment != _RECURSIVE and _RECURSIVE in segment:
            raise PathGlobError(f"'**' must be a whole segment: {text!r}")
    return segments


def _validate_path(path: object) -> tuple[str, ...]:
    text = _check_text(path, "path")
    return _split_segments(text, "path")


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be str, got {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION):], negated=True)
    return GlobRule(text, negated=False)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    # reachable[j] is True when pattern[:i] can consume path[:j].
    width = len(path) + 1
    reachable = [False] * width
    reachable[0] = True
    for part in pattern:
        nxt = [False] * width
        if part == _RECURSIVE:
            seen = False
            for j in range(width):
                seen = seen or reachable[j]
                nxt[j] = seen
        else:
            for j in range(len(path)):
                if reachable[j] and fnmatchcase(path[j], part):
                    nxt[j + 1] = True
        reachable = nxt
    return reachable[len(path)]


def match_path(pattern: str, path: str) -> bool:
    """Return True when the whole ``path`` matches ``pattern``.

    Raises :class:`PathGlobError` if either argument is malformed.
    """
    pattern_segments = _validate_pattern(pattern)
    path_segments = _validate_path(path)
    return _match_segments(pattern_segments, path_segments)


def _coerce_rule(rule: object) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise PathGlobError(f"rule must be GlobRule or str, got {type(rule).__name__}")


def _as_sequence(value: object, what: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)):
        raise PathGlobError(f"{what} must be a collection of items, not {type(value).__name__}")
    if not isinstance(value, Iterable):
        raise PathGlobError(f"{what} must be iterable, got {type(value).__name__}")
    return list(value)


def select_paths(paths: Iterable[str], rules: Iterable[RuleLike]) -> tuple[str, ...]:
    """Apply ``rules`` in order to ``paths`` and return the sorted survivors.

    Each path is validated, duplicates collapse, and empty ``paths`` or
    ``rules`` yield an empty tuple.
    """
    candidates = sorted({_check_text(p, "path") for p in _as_sequence(paths, "paths")})
    for candidate in candidates:
        _validate_path(candidate)
    compiled = [_coerce_rule(rule) for rule in _as_sequence(rules, "rules")]

    selected: set[str] = set()
    for rule in compiled:
        pattern = _validate_pattern(rule.pattern)
        for candidate in candidates:
            if _match_segments(pattern, candidate.split(_SEPARATOR)):
                if rule.negated:
                    selected.discard(candidate)
                else:
                    selected.add(candidate)
    return tuple(sorted(selected))
