"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and paths are relative, ``/``-separated strings.  A pattern is split
into segments; ``*``, ``?`` and ``[...]`` match inside one segment only and
never cross ``/``.  A segment that is exactly ``**`` matches zero or more whole
segments.  Other ``**`` occurrences behave like ``*``.  Wildcards also match a
leading ``.``; there is no hidden-file exemption.

A rule prefixed with ``!`` is a negation.  Rules are applied in order and the
last rule that matches a path decides whether it is kept, so a later negation
removes paths an earlier rule included.  Paths that no rule matches are not
kept.

Malformed patterns, paths and rule records raise :class:`PathGlobError`.
Absolute paths, empty segments, ``.`` and ``..`` segments, backslashes and
control characters are rejected, so no input can name a location outside the
relative tree.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "glob_match",
    "match_paths",
    "parse_rule",
    "parse_rules",
]

_RECURSIVE = "**"
_NEGATION = "!"
_FORBIDDEN_CHARS = frozenset("\\")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, or rule records."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise PathGlobError("GlobRule.pattern must be a str")
        if type(self.negated) is not bool:
            raise PathGlobError("GlobRule.negated must be a bool")
        _validate_relative(self.pattern, "pattern")
        _segments_of(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True when ``path`` matches this rule's pattern."""
        return glob_match(self.pattern, path)


def _validate_relative(text: str, kind: str) -> None:
    """Reject text that is not a clean relative POSIX path (or pattern)."""
    if text == "":
        raise PathGlobError(f"{kind} must be a non-empty string")
    if any(ch == "\x00" or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise PathGlobError(f"{kind} contains control characters: {text!r}")
    if any(ch in _FORBIDDEN_CHARS for ch in text):
        raise PathGlobError(f"{kind} must not contain backslashes: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{kind} must be relative, not absolute: {text!r}")
    for segment in text.split("/"):
        if segment == "":
            raise PathGlobError(f"{kind} has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{kind} must not contain {segment!r} segments: {text!r}")


def _segments_of(pattern: str) -> tuple[str, ...]:
    """Split a validated pattern into segments and compile each one once."""
    segments = tuple(pattern.split("/"))
    for segment in segments:
        if segment != _RECURSIVE:
            _compile_segment(segment)
    return segments


@lru_cache(maxsize=4096)
def _compile_segment(segment: str) -> re.Pattern[str]:
    """Compile one pattern segment (no ``/``) into an anchored regex."""
    parts: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            # Consecutive stars collapse; a lone "**" inside a segment acts as "*".
            while i + 1 < n and segment[i + 1] == "*":
                i += 1
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        elif ch == "[":
            end = _find_class_end(segment, i)
            parts.append(_class_regex(segment[i + 1 : end]))
            i = end
        else:
            parts.append(re.escape(ch))
        i += 1
    return re.compile("".join(parts), re.DOTALL)


def _find_class_end(segment: str, start: int) -> int:
    """Return the index of the ``]`` closing the class opened at ``start``."""
    i = start + 1
    if i < len(segment) and segment[i] in "!^":
        i += 1
    if i < len(segment) and segment[i] == "]":
        i += 1  # a leading ']' is a literal member
    while i < len(segment):
        if segment[i] == "]":
            return i
        i += 1
    raise PathGlobError(f"unterminated '[' in pattern segment {segment!r}")


def _class_regex(body: str) -> str:
    """Translate the inside of a ``[...]`` class into a regex character class."""
    negate = False
    if body[:1] in ("!", "^"):
        negate = True
        body = body[1:]
    if not body:
        raise PathGlobError("empty character class in pattern")
    members: list[str] = []
    i = 0
    while i < len(body):
        if i + 2 < len(body) and body[i + 1] == "-":
            lo, hi = body[i], body[i + 2]
            if lo > hi:
                raise PathGlobError(f"reversed range {lo}-{hi} in character class")
            members.append(f"{re.escape(lo)}-{re.escape(hi)}")
            i += 3
        else:
            members.append(re.escape(body[i]))
            i += 1
    # Segments never contain "/", so a negated class cannot match it either.
    return "[" + ("^" if negate else "") + "".join(members) + "]"


def _split_path(path: str) -> tuple[str, ...]:
    _validate_relative(path, "path")
    return tuple(path.split("/"))


def glob_match(pattern: str, path: str) -> bool:
    """Return True when the relative ``path`` matches ``pattern``.

    Both arguments are validated; invalid input raises :class:`PathGlobError`.
    """
    if type(pattern) is not str:
        raise PathGlobError("pattern must be a str")
    if type(path) is not str:
        raise PathGlobError("path must be a str")
    _validate_relative(pattern, "pattern")
    segments = _segments_of(pattern)
    parts = _split_path(path)
    return _match_segments(segments, parts, 0, 0)


def _match_segments(
    pattern: tuple[str, ...], path: tuple[str, ...], pi: int, si: int
) -> bool:
    """Match ``pattern[pi:]`` against ``path[si:]`` with ``**`` backtracking."""
    while pi < len(pattern):
        seg = pattern[pi]
        if seg == _RECURSIVE:
            # Collapse runs of "**" and try every possible number of segments.
            while pi + 1 < len(pattern) and pattern[pi + 1] == _RECURSIVE:
                pi += 1
            if pi + 1 == len(pattern):
                return True
            for k in range(si, len(path) + 1):
                if _match_segments(pattern, path, pi + 1, k):
                    return True
            return False
        if si >= len(path):
            return False
        if _compile_segment(seg).fullmatch(path[si]) is None:
            return False
        pi += 1
        si += 1
    return si == len(path)


def parse_rule(record: object) -> GlobRule:
    """Build a :class:`GlobRule` from a ``str`` (``!`` prefix negates) or a ``GlobRule``."""
    if type(record) is GlobRule:
        return record
    if type(record) is not str:
        raise PathGlobError(f"rule must be a str or GlobRule, got {type(record).__name__}")
    negated = record.startswith(_NEGATION)
    pattern = record[1:] if negated else record
    return GlobRule(pattern=pattern, negated=negated)


def parse_rules(records: object) -> tuple[GlobRule, ...]:
    """Parse a sequence of rule records, preserving order."""
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise PathGlobError("rules must be a list or tuple of rule records")
    return tuple(parse_rule(record) for record in records)


def match_paths(rules: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths kept by the ordered ``rules``.

    ``rules`` is a list or tuple of rule records (see :func:`parse_rule`).  A
    path is kept when the last rule matching it is not a negation.  Paths that
    no rule matches are dropped.  An empty rule list keeps nothing.
    """
    parsed = parse_rules(rules)
    if isinstance(paths, (str, bytes, bytearray)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of str, not a single string")
    kept: set[str] = set()
    for path in paths:
        if type(path) is not str:
            raise PathGlobError(f"path must be a str, got {type(path).__name__}")
        _split_path(path)
        decision = False
        for rule in parsed:
            if glob_match(rule.pattern, path):
                decision = not rule.negated
        if decision:
            kept.add(path)
    return tuple(sorted(kept))
