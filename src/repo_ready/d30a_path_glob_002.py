"""POSIX glob matching for repository paths (variant d30a-002).

Patterns and paths are plain ``str`` values using ``/`` as the separator.

Pattern syntax, matched one path segment at a time:

* ``*`` matches any run of characters within one segment, ``?`` matches one.
* ``[...]`` and ``[!...]`` match one character from a set or its complement.
* A segment that is exactly ``**`` matches zero or more segments.
* Wildcards (``*``, ``?``, ``[...]``, ``**``) never match a segment that starts
  with ``.``; a leading dot must be written literally, as in POSIX shells.
* A leading ``!`` negates a pattern.  In :func:`select_paths` the last pattern
  that matches a path decides whether it is kept, so ``["src/**", "!src/gen/**"]``
  keeps ``src`` files except generated ones.

Paths must be relative, use no empty segments, contain no ``.`` segments and
never climb out of the root with ``..``.

Errors: wrong Python types raise :class:`TypeError`; malformed values raise
:class:`GlobError` (a :class:`ValueError`); ``..`` or absolute paths raise
:class:`GlobTraversalError`, a :class:`GlobError` subclass.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobError",
    "GlobRule",
    "GlobTraversalError",
    "match_path",
    "normalize_path",
    "parse_rule",
    "select_paths",
]

_SEPARATOR = "/"
_NEGATION = "!"
_RECURSIVE = "**"


class GlobError(ValueError):
    """Raised for malformed patterns or paths."""


class GlobTraversalError(GlobError):
    """Raised for absolute paths and ``..`` segments that escape the root."""


@dataclass(frozen=True)
class GlobRule:
    """A parsed pattern: its source text, negation flag and segments."""

    text: str
    negated: bool
    segments: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("GlobRule.text must be a str")
        if not isinstance(self.negated, bool):
            raise TypeError("GlobRule.negated must be a bool")
        if not isinstance(self.segments, tuple) or not all(
            isinstance(segment, str) for segment in self.segments
        ):
            raise TypeError("GlobRule.segments must be a tuple of str")
        if not self.segments:
            raise GlobError("GlobRule.segments must not be empty")


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if "\0" in value:
        raise GlobError(f"{what} must not contain NUL characters")
    return value


def _check_brackets(segment: str) -> None:
    index = 0
    while index < len(segment):
        if segment[index] != "[":
            index += 1
            continue
        cursor = index + 1
        if cursor < len(segment) and segment[cursor] == _NEGATION:
            cursor += 1
        if cursor < len(segment) and segment[cursor] == "]":
            cursor += 1
        close = segment.find("]", cursor)
        if close < 0:
            raise GlobError(f"unclosed '[' in segment {segment!r}")
        index = close + 1


def _split_segments(body: str, what: str) -> tuple[str, ...]:
    if body.startswith(_SEPARATOR):
        raise GlobTraversalError(f"{what} must be relative, got {body!r}")
    segments = tuple(body.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise GlobError(f"{what} {body!r} has an empty segment")
        if segment == "..":
            raise GlobTraversalError(f"{what} {body!r} escapes the root with '..'")
        if segment == ".":
            raise GlobError(f"{what} {body!r} contains a '.' segment")
    return segments


def parse_rule(text: str) -> GlobRule:
    """Parse one pattern, including an optional leading ``!`` negation."""
    checked = _check_text(text, "pattern")
    negated = checked.startswith(_NEGATION)
    body = checked[1:] if negated else checked
    if not body:
        raise GlobError("pattern must not be only '!'")
    segments = _split_segments(body, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise GlobError(f"'**' must be a whole segment in pattern {text!r}")
        if segment != _RECURSIVE:
            _check_brackets(segment)
    return GlobRule(text=checked, negated=negated, segments=segments)


def normalize_path(path: str) -> tuple[str, ...]:
    """Validate a relative POSIX path and return its segments."""
    checked = _check_text(path, "path")
    return _split_segments(checked, "path")


def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


def _match_segments(patterns: tuple[str, ...], names: tuple[str, ...]) -> bool:
    # reach[i][j]: pattern segments i.. can match name segments j..
    count_p, count_n = len(patterns), len(names)
    reach = [[False] * (count_n + 1) for _ in range(count_p + 1)]
    reach[count_p][count_n] = True
    for i in range(count_p - 1, -1, -1):
        for j in range(count_n, -1, -1):
            if patterns[i] == _RECURSIVE:
                ok = reach[i + 1][j] or (
                    j < count_n
                    and not names[j].startswith(".")
                    and reach[i][j + 1]
                )
            else:
                ok = (
                    j < count_n
                    and _segment_matches(patterns[i], names[j])
                    and reach[i + 1][j + 1]
                )
            reach[i][j] = ok
    return reach[0][0]


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches ``pattern``.

    A negated pattern (leading ``!``) is rejected here because a bare match
    has no negation meaning; use :func:`select_paths` for negation rules.
    """
    rule = parse_rule(pattern)
    if rule.negated:
        raise GlobError("match_path does not accept negated patterns; use select_paths")
    return _match_segments(rule.segments, normalize_path(path))


def select_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths kept by the pattern list.

    Patterns are applied in order and the last one matching a path decides:
    a positive pattern keeps it, a negated one drops it.  A path matched by no
    pattern is dropped.  Every pattern and path is validated, even when the
    result would not depend on it.
    """
    if isinstance(patterns, (str, bytes)) or isinstance(paths, (str, bytes)):
        raise TypeError("patterns and paths must be iterables of str, not a single string")
    if not isinstance(patterns, Iterable) or not isinstance(paths, Iterable):
        raise TypeError("patterns and paths must be iterables of str")
    rules = tuple(parse_rule(pattern) for pattern in patterns)
    kept: set[str] = set()
    for path in paths:
        segments = normalize_path(path)
        keep = False
        for rule in rules:
            if _match_segments(rule.segments, segments):
                keep = not rule.negated
        if keep:
            kept.add(path)
    return tuple(sorted(kept))
