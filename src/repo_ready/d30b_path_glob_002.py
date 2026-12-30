"""POSIX-style glob matching for repository-relative paths (variant d30b-002).

Paths and patterns are relative POSIX paths made of ``/``-separated segments.
Inside a segment:

- ``*`` matches any run of characters, ``?`` exactly one character;
- ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it, ``a-z`` is a range, and ``]`` first in the set is literal;
- ``\\`` quotes the next character;
- a segment that is exactly ``**`` matches zero or more whole segments.

As in POSIX shells, wildcards never match a leading ``.`` in a name unless the
pattern segment itself starts with a literal ``.``; ``**`` does not descend
into dot-named directories either.

A rule is a pattern, optionally negated with a leading ``!``.
:func:`path_glob` keeps a path when the *last* rule matching it is positive, so
later negations carve exceptions out of earlier includes.  Results are sorted
and de-duplicated, so identical inputs always give identical output.

Error contract: a value of the wrong Python type raises :class:`TypeError`;
a str that is malformed (empty, absolute, containing ``.``/``..`` segments,
NUL, empty segments, unterminated brackets, trailing backslash, ...) raises
:class:`PathGlobError`, a :class:`ValueError` subclass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Union

__all__ = [
    "GlobRule",
    "PathGlobError",
    "glob_match",
    "parse_rule",
    "path_glob",
]

RECURSIVE_SEGMENT = "**"
_CURRENT = "."
_PARENT = ".."
_NEGATION_PREFIX = "!"


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, negated when ``negated`` is true."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError("pattern must be a str")
        if not isinstance(self.negated, bool):
            raise TypeError("negated must be a bool")
        _validate_pattern(self.pattern)


RuleLike = Union[str, GlobRule]


def parse_rule(text: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise TypeError("rule must be a str")
    if text.startswith(_NEGATION_PREFIX):
        return GlobRule(text[len(_NEGATION_PREFIX):], negated=True)
    return GlobRule(text, negated=False)


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches ``pattern`` (no negation handling)."""
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise TypeError("pattern and path must be str")
    _validate_pattern(pattern)
    return _segments_match(tuple(pattern.split("/")), _split_path(path))


def path_glob(paths: Iterable[str], rules: Iterable[RuleLike]) -> tuple[str, ...]:
    """Return the sorted paths kept by ``rules``.

    ``paths`` is any non-string iterable of relative POSIX paths; ``rules`` is
    any non-string iterable of ``str`` (parsed with :func:`parse_rule`) or
    :class:`GlobRule`.  A path is kept when the last matching rule is positive;
    a path matched by no rule is dropped.  Empty ``paths`` or ``rules`` give
    an empty tuple.  Traversal such as ``../x`` or ``a/../b`` raises
    :class:`PathGlobError` in either argument.
    """
    checked_paths = [_checked_path(path) for path in _iterate(paths, "paths")]
    compiled_rules: list[GlobRule] = []
    for rule in _iterate(rules, "rules"):
        if isinstance(rule, str):
            compiled_rules.append(parse_rule(rule))
        elif isinstance(rule, GlobRule):
            compiled_rules.append(rule)
        else:
            raise TypeError("each rule must be a str or GlobRule")

    kept: set[str] = set()
    for path in checked_paths:
        segments = tuple(path.split("/"))
        included = False
        for rule in compiled_rules:
            if _segments_match(tuple(rule.pattern.split("/")), segments):
                included = not rule.negated
        if included:
            kept.add(path)
    return tuple(sorted(kept))


# --- validation -----------------------------------------------------------


def _iterate(values: Iterable[object], name: str) -> Iterable[object]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of str, not a single string")
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable")
    return values


def _checked_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError("each path must be a str")
    _validate_path(path)
    return path


def _validate_path(path: str) -> None:
    if not path:
        raise PathGlobError("path must not be empty")
    _check_common(path, "path")
    if path.startswith("/"):
        raise PathGlobError("path must be relative, not absolute")
    for segment in path.split("/"):
        if segment == _PARENT:
            raise PathGlobError("path must not contain '..' segments")
        if segment == "" or segment == _CURRENT:
            raise PathGlobError("path must be normalized: no empty or '.' segments")


def _split_path(path: str) -> tuple[str, ...]:
    _validate_path(path)
    return tuple(path.split("/"))


def _validate_pattern(pattern: str) -> None:
    if not pattern:
        raise PathGlobError("pattern must not be empty")
    _check_common(pattern, "pattern")
    if pattern.startswith("/"):
        raise PathGlobError("pattern must be relative, not absolute")
    for segment in pattern.split("/"):
        if segment == _PARENT:
            raise PathGlobError("pattern must not contain '..' segments")
        if segment == "" or segment == _CURRENT:
            raise PathGlobError("pattern must be normalized: no empty or '.' segments")
        if segment != RECURSIVE_SEGMENT:
            _compile_segment(segment)


def _check_common(text: str, kind: str) -> None:
    if "\x00" in text:
        raise PathGlobError(f"{kind} must not contain NUL characters")


# --- segment compilation --------------------------------------------------


@lru_cache(maxsize=4096)
def _compile_segment(segment: str) -> tuple[re.Pattern[str], bool]:
    """Compile one non-``**`` segment.

    Returns the regex and whether the segment may match a dot-leading name
    (true only when it starts with a literal ``.``).
    """
    parts: list[str] = []
    leads_with_dot = False
    i = 0
    n = len(segment)
    while i < n:
        char = segment[i]
        if char == "\\":
            if i + 1 >= n:
                raise PathGlobError("pattern ends with an unfinished backslash escape")
            literal = segment[i + 1]
            parts.append(re.escape(literal))
            token_is_dot = literal == "."
            i += 2
        elif char == "*":
            parts.append(".*")
            token_is_dot = False
            i += 1
        elif char == "?":
            parts.append(".")
            token_is_dot = False
            i += 1
        elif char == "[":
            regex, i = _parse_bracket(segment, i)
            parts.append(regex)
            token_is_dot = False
        else:
            parts.append(re.escape(char))
            token_is_dot = char == "."
            i += 1
        if not parts[1:]:
            leads_with_dot = token_is_dot
    return re.compile("".join(parts), re.DOTALL), leads_with_dot


def _parse_bracket(segment: str, start: int) -> tuple[str, int]:
    """Parse ``[...]`` beginning at ``start``; return (regex, index after ``]``)."""
    n = len(segment)
    j = start + 1
    negate = False
    if j < n and segment[j] in "!^":
        negate = True
        j += 1
    items: list[str] = []
    first = True
    while True:
        if j >= n:
            raise PathGlobError("unterminated bracket expression in pattern")
        char = segment[j]
        if char == "]" and not first:
            j += 1
            break
        if char == "\\":
            j += 1
            if j >= n:
                raise PathGlobError("pattern ends with an unfinished backslash escape")
            char = segment[j]
        if j + 2 < n and segment[j + 1] == "-" and segment[j + 2] != "]":
            high = segment[j + 2]
            if high < char:
                raise PathGlobError("reversed range in bracket expression")
            items.append(f"{re.escape(char)}-{re.escape(high)}")
            j += 3
        else:
            items.append(re.escape(char))
            j += 1
        first = False
    prefix = "^" if negate else ""
    return f"[{prefix}{''.join(items)}]", j


# --- matching -------------------------------------------------------------


def _segment_matches(pattern_segment: str, name: str) -> bool:
    regex, dot_ok = _compile_segment(pattern_segment)
    if name.startswith(".") and not dot_ok:
        return False
    return regex.fullmatch(name) is not None


def _segments_match(pattern: tuple[str, ...], names: tuple[str, ...]) -> bool:
    """Dynamic programme over segments; ``reach[k]`` means the remaining
    pattern segments match ``names[k:]``.  Iterative, so depth is bounded."""
    count = len(names)
    reach = [False] * (count + 1)
    reach[count] = True
    for segment in reversed(pattern):
        new = [False] * (count + 1)
        if segment == RECURSIVE_SEGMENT:
            new[count] = reach[count]
            for k in range(count - 1, -1, -1):
                visible = not names[k].startswith(".")
                new[k] = reach[k] or (visible and new[k + 1])
        else:
            for k in range(count):
                new[k] = reach[k + 1] and _segment_matches(segment, names[k])
        reach = new
    return reach[0]
