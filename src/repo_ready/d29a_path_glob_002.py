"""POSIX-style glob matching for repository-relative paths (variant d29a-002).

Paths and patterns are relative, ``/``-separated and canonical: no leading
``/``, no empty segments (``a//b``, trailing ``/``), no ``.`` or ``..``
segments, no NUL characters, and at most :data:`MAX_LENGTH` characters.
Violations raise :class:`PathGlobError`.

Pattern syntax, matched one segment at a time:

- ``*``, ``?`` and ``[...]`` match within a single segment and never cross
  ``/`` (the standard :mod:`fnmatch` rules, case-sensitive, no dotfile rule).
- A segment that is exactly ``**`` matches zero or more whole segments.

Rules are applied in order.  A pattern beginning with ``!`` is a negation that
removes previously selected paths; later rules may select them again.
:func:`path_glob` returns the surviving paths as a sorted tuple of unique
strings, so the same inputs always give the same output.

Wrong types raise :class:`TypeError`; malformed values raise
:class:`PathGlobError`, a :class:`ValueError` subclass.  Empty collections are
valid and produce empty results.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "MAX_LENGTH",
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "path_glob",
]

MAX_LENGTH = 4096
"""Longest accepted path or pattern, in characters."""

_SEP = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_FORBIDDEN_SEGMENTS = frozenset({"", ".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns, or rules."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{what} exceeds {MAX_LENGTH} characters")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL")
    if value.startswith(_SEP):
        raise PathGlobError(f"{what} must be relative, not absolute")
    for segment in value.split(_SEP):
        if segment in _FORBIDDEN_SEGMENTS:
            raise PathGlobError(
                f"{what} has a forbidden segment {segment!r}; "
                "empty, '.' and '..' segments are rejected"
            )
    return value


def _check_pattern(value: object, what: str) -> str:
    """Validate pattern text (without any leading ``!``)."""
    return _check_text(value, what)


def _split(text: str) -> tuple[str, ...]:
    return tuple(text.split(_SEP))


def _segment_match(pattern_segments: Sequence[str], path_segments: Sequence[str]) -> bool:
    """Return whether the segment lists match, with ``**`` spanning zero or more."""
    count = len(path_segments)
    # ``after[i]`` says whether pattern_segments[pi+1:] matches path_segments[i:].
    after = [i == count for i in range(count + 1)]
    for segment in reversed(pattern_segments):
        current = [False] * (count + 1)
        if segment == _RECURSIVE:
            # Zero segments (after[i]) or consume one more and stay on "**".
            current[count] = after[count]
            for i in range(count - 1, -1, -1):
                current[i] = after[i] or current[i + 1]
        else:
            for i in range(count):
                current[i] = after[i + 1] and fnmatchcase(path_segments[i], segment)
        after = current
    return after[0]


def match_path(pattern: str, path: str) -> bool:
    """Return True when the canonical ``path`` matches the canonical ``pattern``.

    ``pattern`` must not start with ``!``; negation is handled by :func:`path_glob`.
    """
    pattern = _check_pattern(pattern, "pattern")
    path = _check_text(path, "path")
    return _segment_match(_split(pattern), _split(path))


@dataclass(frozen=True)
class GlobRule:
    """One pattern together with whether it selects or removes paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _check_pattern(self.pattern, "pattern")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")

    def __str__(self) -> str:
        return (_NEGATION if self.negated else "") + self.pattern


def parse_rule(text: object) -> GlobRule:
    """Turn ``"!pat"`` or ``"pat"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    if not body:
        raise PathGlobError("rule must name a pattern after '!'" if negated else "rule must not be empty")
    return GlobRule(pattern=body, negated=negated)


def _as_list(value: object, what: str) -> list[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise TypeError(f"{what} must be an iterable of items, not {type(value).__name__}")
    return list(value)


def path_glob(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> tuple[str, ...]:
    """Select the paths that the ordered ``rules`` keep.

    Every path and every rule is validated before any matching happens.  Each
    rule is applied in order: a positive rule adds the paths it matches, and a
    negated rule (``"!pat"`` or ``GlobRule(pat, negated=True)``) removes them.
    The result is a sorted tuple of unique paths drawn from ``paths``.
    """
    candidates = _as_list(paths, "paths")
    checked_paths: set[str] = set()
    for item in candidates:
        checked_paths.add(_check_text(item, "path"))

    parsed: list[GlobRule] = []
    for item in _as_list(rules, "rules"):
        if isinstance(item, GlobRule):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_rule(item))
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(item).__name__}")

    split_paths = {path: _split(path) for path in checked_paths}
    selected: set[str] = set()
    for rule in parsed:
        pattern_segments = _split(rule.pattern)
        hits = {p for p, segments in split_paths.items() if _segment_match(pattern_segments, segments)}
        if rule.negated:
            selected -= hits
        else:
            selected |= hits
    return tuple(sorted(selected))
