"""POSIX-style glob matching for relative repository paths (variant d28f-222).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches exactly
  one character and ``[...]`` matches one character from a set or range
  (``[!...]`` negates the set).  None of them ever crosses ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
  ``**`` anywhere else in a segment is rejected.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* Following POSIX, a leading ``.`` in a name is only matched by a pattern
  segment that starts with a literal ``.``; wildcards and ``**`` never match
  hidden names implicitly.

A :class:`GlobRule` whose text starts with ``!`` is a negation.
:func:`select_paths` evaluates rules in order and the last matching rule
decides whether a path is selected; paths no rule matches are left out.

Patterns and paths must be relative and normalized: absolute paths, empty
segments, ``.`` segments and ``..`` traversal are rejected with
:class:`GlobError`, as are backslashes and NUL bytes in paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


@dataclass(frozen=True)
class _Segment:
    regex: re.Pattern[str]
    explicit_dot: bool

    def matches(self, name: str) -> bool:
        if name.startswith(".") and not self.explicit_dot:
            return False
        return self.regex.fullmatch(name) is not None


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules deselect matching paths.

    Build rules from text with :meth:`parse`, which turns a leading ``!`` into
    ``negated=True`` (use ``\\!`` for a literal leading ``!``).
    """

    pattern: str
    negated: bool = False
    _segments: tuple[_Segment | None, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "_segments", _compile(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        if not isinstance(text, str):
            raise GlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring ``negated``."""
        return _match_segments(self._segments, _split_path(path))


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches ``pattern`` (``!`` has no special meaning)."""
    return GlobRule(pattern).matches(path)


def select_paths(rules: Sequence[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the de-duplicated ``paths`` selected by ``rules``, sorted by segment.

    For each path the last matching rule wins: a plain rule selects it and a
    negated rule deselects it.  Sorting compares segment tuples, so ``a/b``
    sorts before ``a-b`` and the result never depends on input order.
    """
    compiled = _coerce_rules(rules)
    if isinstance(paths, str):
        raise GlobError("paths must be an iterable of strings, not a string")
    selected: set[tuple[str, ...]] = set()
    for path in paths:
        names = _split_path(path)
        included = False
        for rule in compiled:
            if _match_segments(rule._segments, names):
                included = not rule.negated
        if included:
            selected.add(names)
    return tuple("/".join(names) for names in sorted(selected))


def _coerce_rules(rules: Sequence[str | GlobRule]) -> tuple[GlobRule, ...]:
    if isinstance(rules, str) or not isinstance(rules, Sequence):
        raise GlobError("rules must be a sequence of strings or GlobRule objects")
    compiled = []
    for rule in rules:
        compiled.append(rule if isinstance(rule, GlobRule) else GlobRule.parse(rule))
    return tuple(compiled)


def _split_path(path: str) -> tuple[str, ...]:
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise GlobError("path must be a non-empty string")
    if "\x00" in path:
        raise GlobError(f"path {path!r} contains a NUL byte")
    if "\\" in path:
        raise GlobError(f"path {path!r} must use '/' separators")
    _check_relative(path, "path")
    return tuple(path.split("/"))


def _check_relative(text: str, kind: str) -> None:
    if text.startswith("/"):
        raise GlobError(f"{kind} {text!r} must be relative")
    for segment in text.split("/"):
        if segment == "..":
            raise GlobError(f"{kind} {text!r} contains '..' traversal")
        if segment in ("", "."):
            raise GlobError(f"{kind} {text!r} must not contain empty or '.' segments")


def _compile(pattern: str) -> tuple[_Segment | None, ...]:
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    if not pattern:
        raise GlobError("pattern must be a non-empty string")
    if "\x00" in pattern:
        raise GlobError(f"pattern {pattern!r} contains a NUL byte")
    _check_relative(pattern, "pattern")
    return tuple(
        None if segment == _RECURSIVE else _compile_segment(segment, pattern)
        for segment in pattern.split("/")
    )


def _compile_segment(segment: str, pattern: str) -> _Segment:
    parts: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        i += 1
        if char == "\\":
            if i == len(segment):
                raise GlobError(f"pattern {pattern!r} has a dangling escape")
            parts.append(re.escape(segment[i]))
            i += 1
        elif char == "*":
            if i < len(segment) and segment[i] == "*":
                raise GlobError(f"pattern {pattern!r}: '**' must be a whole segment")
            parts.append(".*")
        elif char == "?":
            parts.append(".")
        elif char == "[":
            i = _compile_bracket(segment, i, pattern, parts)
        else:
            parts.append(re.escape(char))
    try:
        regex = re.compile("".join(parts), re.DOTALL)
    except re.error:
        raise GlobError(f"pattern {pattern!r} has an invalid character range") from None
    explicit_dot = segment.startswith(".") or segment.startswith("\\.")
    return _Segment(regex, explicit_dot)


def _compile_bracket(segment: str, start: int, pattern: str, parts: list[str]) -> int:
    """Append the class opened at ``segment[start - 1]``; return the index after it."""
    i = start
    negate = i < len(segment) and segment[i] == "!"
    if negate:
        i += 1
    body_start = i
    if i < len(segment) and segment[i] == "]":
        i += 1  # a leading ']' is a literal member of the set
    while i < len(segment) and segment[i] != "]":
        i += 1
    if i == len(segment):
        raise GlobError(f"pattern {pattern!r} has an unterminated '['")
    body = "".join(c if c == "-" else re.escape(c) for c in segment[body_start:i])
    parts.append(f"[{'^' if negate else ''}{body}]")
    return i + 1


def _match_segments(segments: tuple[_Segment | None, ...], names: tuple[str, ...]) -> bool:
    @cache
    def step(i: int, j: int) -> bool:
        if i == len(segments):
            return j == len(names)
        segment = segments[i]
        if segment is None:
            if step(i + 1, j):
                return True
            return j < len(names) and not names[j].startswith(".") and step(i, j + 1)
        return j < len(names) and segment.matches(names[j]) and step(i + 1, j + 1)

    return step(0, 0)
