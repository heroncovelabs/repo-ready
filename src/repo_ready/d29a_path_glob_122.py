"""POSIX glob matching for repository-relative paths (variant d29a-122).

Patterns and paths are relative, ``/``-separated strings.  Matching follows
POSIX rules, one path segment at a time:

- ``*`` matches any run of characters within one segment, ``?`` exactly one.
- ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it and ``a-z`` denotes a range.  ``\\`` escapes the next character.
- Wildcards never match a leading ``.`` of a segment unless the pattern spells
  that dot literally, so ``*`` does not select ``.env``.
- A segment that is exactly ``**`` matches zero or more whole segments, but it
  never consumes a segment that starts with ``.``.

Traversal and malformed input are rejected rather than normalised: absolute
paths, empty segments (``a//b``, trailing ``/``), ``.`` and ``..`` segments,
NUL characters and backslash separators in paths all raise
:class:`PathGlobError`.  Pattern text is validated in the same way, and an
unclosed bracket expression or a trailing escape is an error too.

:func:`select_paths` applies an ordered list of patterns with gitignore-style
negation: a leading ``!`` on a pattern removes matching paths, and for each
path the last pattern that matches it decides whether it is selected.  The
result is a sorted, de-duplicated tuple, so equal inputs always give equal
output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobPattern",
    "PathGlobError",
    "match_path",
    "parse_pattern",
    "select_paths",
]

_DOUBLE_STAR = "**"
_NEGATION = "!"
_ESCAPE = "\\"
_SEPARATOR = "/"
_DOT = "."
_PARENT = ".."
_NEGATED_CLASS_MARKERS = frozenset("!^")


class PathGlobError(ValueError):
    """Raised for malformed patterns, malformed paths, or wrong argument types."""


@dataclass(frozen=True)
class _Segment:
    """One compiled pattern segment; ``regex`` is None for ``**``."""

    regex: re.Pattern[str] | None
    literal_dot: bool


@dataclass(frozen=True)
class GlobPattern:
    """A validated pattern: ``body`` is the text without any leading ``!``."""

    body: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not _is_str(self.body):
            raise PathGlobError("pattern body must be a string")
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile_body(self.body)

    def matches(self, path: str) -> bool:
        """Return True when ``path`` matches this pattern's body."""
        return _match_segments(_compile_body(self.body), _split_path(path))


def _is_str(value: object) -> bool:
    return isinstance(value, str)


def _split_path(path: str) -> tuple[str, ...]:
    """Validate a concrete path and return its segments."""
    if not _is_str(path):
        raise PathGlobError("path must be a string")
    if not path:
        raise PathGlobError("path must not be empty")
    if "\x00" in path:
        raise PathGlobError("path must not contain NUL characters")
    if "\\" in path:
        raise PathGlobError("path must use '/' separators only")
    if path.startswith(_SEPARATOR):
        raise PathGlobError("path must be relative")
    segments = tuple(path.split(_SEPARATOR))
    for segment in segments:
        if segment in ("", _DOT, _PARENT):
            raise PathGlobError("path must not contain empty, '.' or '..' segments")
    return segments


def _compile_segment(text: str) -> _Segment:
    """Translate one pattern segment (no ``/``) into an anchored regex."""
    parts: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "*":
            if not parts or parts[-1] != "[^/]*":
                parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == _ESCAPE:
            if index + 1 >= length:
                raise PathGlobError("pattern must not end with a bare escape")
            index += 1
            parts.append(re.escape(text[index]))
        elif char == "[":
            index, bracket = _compile_bracket(text, index)
            parts.append(bracket)
            continue
        else:
            parts.append(re.escape(char))
        index += 1
    literal_dot = text.startswith(_DOT) or text.startswith(_ESCAPE + _DOT)
    return _Segment(re.compile("".join(parts)), literal_dot)


def _compile_bracket(text: str, start: int) -> tuple[int, str]:
    """Parse the bracket expression beginning at ``text[start]``."""
    index = start + 1
    length = len(text)
    negated = index < length and text[index] in _NEGATED_CLASS_MARKERS
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= length:
            raise PathGlobError("unclosed bracket expression in pattern")
        char = text[index]
        if char == "]" and not first:
            index += 1
            break
        first = False
        if char == _ESCAPE:
            index += 1
            if index >= length:
                raise PathGlobError("pattern must not end with a bare escape")
            char = text[index]
        if index + 2 < length and text[index + 1] == "-" and text[index + 2] != "]":
            high = text[index + 2]
            index += 2
            if high == _ESCAPE:
                index += 1
                if index >= length:
                    raise PathGlobError("pattern must not end with a bare escape")
                high = text[index]
            if ord(high) < ord(char):
                raise PathGlobError("bracket range is out of order in pattern")
            items.append(f"{re.escape(char)}-{re.escape(high)}")
        else:
            items.append(re.escape(char))
        index += 1
    prefix = "^" if negated else ""
    return index, "[" + prefix + "".join(items) + "]"


@lru_cache(maxsize=1024)
def _compile_body(body: str) -> tuple[_Segment, ...]:
    """Validate a pattern body and compile each of its segments."""
    if not _is_str(body):
        raise PathGlobError("pattern body must be a string")
    if not body:
        raise PathGlobError("pattern must not be empty")
    if "\x00" in body:
        raise PathGlobError("pattern must not contain NUL characters")
    if body.startswith(_SEPARATOR):
        raise PathGlobError("pattern must be relative")
    segments: list[_Segment] = []
    for text in body.split(_SEPARATOR):
        if text in ("", _DOT, _PARENT):
            raise PathGlobError("pattern must not contain empty, '.' or '..' segments")
        if text == _DOUBLE_STAR:
            segments.append(_Segment(None, False))
        else:
            segments.append(_compile_segment(text))
    return tuple(segments)


def _segment_matches(segment: _Segment, name: str) -> bool:
    if name.startswith(_DOT) and not segment.literal_dot:
        return False
    assert segment.regex is not None
    return segment.regex.fullmatch(name) is not None


def _match_segments(pattern: tuple[_Segment, ...], names: tuple[str, ...]) -> bool:
    """Match compiled segments against path segments without recursion.

    ``reachable`` holds every count of path segments consumed so far that is
    consistent with the pattern prefix processed so far.
    """
    total = len(names)
    reachable = {0}
    for segment in pattern:
        following: set[int] = set()
        if segment.regex is None:
            for start in reachable:
                position = start
                following.add(position)
                while position < total and not names[position].startswith(_DOT):
                    position += 1
                    following.add(position)
        else:
            for position in reachable:
                if position < total and _segment_matches(segment, names[position]):
                    following.add(position + 1)
        if not following:
            return False
        reachable = following
    return total in reachable


def parse_pattern(text: str) -> GlobPattern:
    """Parse one ordered rule, where a leading ``!`` marks a negation."""
    if not _is_str(text):
        raise PathGlobError("pattern must be a string")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobPattern(body=body, negated=negated)


def match_path(pattern: str, path: str) -> bool:
    """Return True when ``path`` matches ``pattern``.

    ``pattern`` must not carry a leading ``!``; negation only has meaning in
    :func:`select_paths`.  Both arguments are validated before matching.
    """
    if not _is_str(pattern):
        raise PathGlobError("pattern must be a string")
    if pattern.startswith(_NEGATION):
        raise PathGlobError("match_path does not accept negated patterns")
    compiled = _compile_body(pattern)
    return _match_segments(compiled, _split_path(path))


def select_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by ordered ``patterns``.

    Every pattern and every path is validated, even one that cannot change
    the result.  A path is selected when the last pattern matching it is not
    negated; paths matched by no pattern are not selected.
    """
    rules = _as_sequence(patterns, "patterns")
    candidates = _as_sequence(paths, "paths")
    parsed = tuple(parse_pattern(rule) for rule in rules)
    selected: set[str] = set()
    for path in candidates:
        _split_path(path)
        included = False
        for rule in parsed:
            if rule.matches(path):
                included = not rule.negated
        if included:
            selected.add(path)
    return tuple(sorted(selected))


def _as_sequence(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise PathGlobError(f"{name} must be an iterable of strings, not a string")
    try:
        return tuple(values)
    except TypeError as exc:
        raise PathGlobError(f"{name} must be an iterable of strings") from exc
