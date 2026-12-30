"""POSIX-style path globbing with ``**``, negation and traversal rejection.

Patterns and paths are repository-relative POSIX strings separated by ``/``.

* ``*`` matches any run of characters within one segment, ``?`` exactly one
  character, and ``[...]`` a single character from a set or range (``[!...]``
  or ``[^...]`` negates the set).  None of them cross a ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
  ``**`` glued to other characters behaves like ``*``, as in POSIX.
* A pattern starting with ``!`` is a negation rule.  :func:`path_glob` applies
  its rules in order and the last rule matching a path decides whether the
  path is kept, so ``["src/**", "!src/gen/**"]`` keeps ``src`` except ``gen``.

Malformed input never matches silently: wrong types, empty or control-character
strings, absolute paths, backslashes, empty / ``.`` / ``..`` segments and
unterminated brackets all raise :class:`PathGlobError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobPattern",
    "PathGlobError",
    "glob_match",
    "parse_pattern",
    "path_glob",
    "validate_path",
]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or collections of them."""


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise PathGlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must be a non-empty string")
    for ch in value:
        if ord(ch) < 32 or ord(ch) == 127:
            raise PathGlobError(f"{what} contains a control character: {value!r}")
    if "\\" in value:
        raise PathGlobError(f"{what} must use '/' separators only: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be repository-relative: {value!r}")
    for segment in value.split(_SEPARATOR):
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid concrete repository path.

    Glob characters are accepted as literal file-name characters here; use
    :func:`glob_match` to match patterns. Raises :class:`PathGlobError` otherwise.
    """
    return _check_text(path, "path")


@lru_cache(maxsize=None)
def _compile_segment(segment: str) -> re.Pattern[str]:
    """Translate one non-``**`` pattern segment into an anchored regex."""
    out: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            k = i + 1
            negated = k < n and segment[k] in "!^"
            if negated:
                k += 1
            body_start = k
            if k < n and segment[k] == "]":  # a leading ']' is a literal member
                k += 1
            while k < n and segment[k] != "]":
                k += 1
            if k >= n:
                raise PathGlobError(f"unterminated '[' in pattern segment {segment!r}")
            body = segment[body_start:k]
            members = "".join(
                ch_in if ch_in == "-" and 0 < idx < len(body) - 1 else re.escape(ch_in)
                for idx, ch_in in enumerate(body)
            )
            klass = ("[^/" if negated else "[") + members + "]"
            try:
                re.compile(klass)
            except re.error as exc:
                raise PathGlobError(f"invalid bracket expression in {segment!r}: {exc}") from None
            out.append(klass)
            i = k + 1
        else:
            out.append(re.escape(ch))
            i += 1
    try:
        return re.compile("".join(out), re.DOTALL)
    except re.error as exc:  # pragma: no cover - translation is always valid
        raise PathGlobError(f"invalid pattern segment {segment!r}: {exc}") from None


def _check_pattern_body(body: str) -> tuple[str, ...]:
    _check_text(body, "pattern")
    segments = tuple(body.split(_SEPARATOR))
    for segment in segments:
        if segment != _RECURSIVE:
            _compile_segment(segment)
    return segments


@dataclass(frozen=True)
class GlobPattern:
    """A validated pattern: ``text`` without its ``!`` prefix, and ``negated``."""

    text: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.negated) is not bool:
            raise PathGlobError("negated must be a bool")
        _check_pattern_body(self.text)

    def matches(self, path: str) -> bool:
        """Return whether this pattern's text matches ``path`` (ignores negation)."""
        segments = tuple(validate_path(path).split(_SEPARATOR))
        return _match_segments(_check_pattern_body(self.text), segments)


def parse_pattern(raw: object) -> GlobPattern:
    """Parse a raw pattern string, honouring one leading ``!`` for negation."""
    if type(raw) is not str:
        raise PathGlobError(f"pattern must be a string, got {type(raw).__name__}")
    negated = raw.startswith(_NEGATION)
    body = raw[1:] if negated else raw
    if body.startswith(_NEGATION):
        raise PathGlobError(f"pattern has repeated negation: {raw!r}")
    return GlobPattern(text=body, negated=negated)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Dynamic programme over (pattern index, path index) for ``**`` support."""
    n, m = len(pattern), len(path)
    reach = [[False] * (m + 1) for _ in range(n + 1)]
    reach[0][0] = True
    for i in range(n):
        seg = pattern[i]
        for j in range(m + 1):
            if not reach[i][j]:
                continue
            if seg == _RECURSIVE:
                reach[i + 1][j] = True  # ** matches zero segments
                if j < m:
                    reach[i][j + 1] = True  # ** swallows one more segment
            elif j < m and _compile_segment(seg).fullmatch(path[j]):
                reach[i + 1][j + 1] = True
    return reach[n][m]


def glob_match(pattern: object, path: object) -> bool:
    """Return whether the non-negated ``pattern`` matches the concrete ``path``.

    Raises :class:`PathGlobError` for invalid arguments, including a pattern
    that starts with ``!`` (use :func:`path_glob` for negation rules).
    """
    if type(pattern) is not str:
        raise PathGlobError(f"pattern must be a string, got {type(pattern).__name__}")
    if pattern.startswith(_NEGATION):
        raise PathGlobError("glob_match takes a non-negated pattern; use path_glob for '!'")
    return GlobPattern(text=pattern).matches(validate_path(path))


def path_glob(patterns: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``patterns``.

    ``patterns`` is a list or tuple of strings.  Each pattern is applied in
    order; a plain pattern selects a matching path and a ``!`` pattern drops
    it, and the last matching rule wins.  ``paths`` is a list, tuple, set or
    frozenset of concrete paths.  Both empty collections give ``()``.
    """
    if not isinstance(patterns, (list, tuple)):
        raise PathGlobError(
            f"patterns must be a list or tuple, got {type(patterns).__name__}"
        )
    if not isinstance(paths, (list, tuple, set, frozenset)):
        raise PathGlobError(f"paths must be a collection of strings, got {type(paths).__name__}")
    rules: tuple[GlobPattern, ...] = tuple(parse_pattern(raw) for raw in patterns)
    selected: set[str] = set()
    for raw_path in paths:
        path = validate_path(raw_path)
        keep = False
        for rule in rules:
            if rule.matches(path):
                keep = not rule.negated
        if keep:
            selected.add(path)
    return tuple(sorted(selected))
