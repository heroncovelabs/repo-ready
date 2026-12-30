"""POSIX-style path globbing with ``**``, negation rules and traversal rejection.

This module is standard-library only and has no side effects.  It matches
*relative* POSIX paths (``a/b/c.txt``) against glob patterns:

* ``*``, ``?`` and ``[...]`` / ``[!...]`` match within one path segment and
  never cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* A name beginning with ``.`` is only matched by a pattern segment that also
  begins with a literal ``.``, and ``**`` never descends into such a name
  (the usual POSIX shell rule for hidden files).
* A rule written as ``!pattern`` is a negation.  :func:`path_glob` evaluates
  rules in order and the last rule that matches a path decides whether the
  path is selected, so a later ``!`` rule can carve exceptions out of an
  earlier positive rule.

Every input is validated before use.  Absolute paths, ``.``/``..`` segments,
empty segments, backslashes, control characters and over-long values are
rejected with :class:`PathGlobError`, as are values of the wrong type.  No
escape syntax is supported, so backslashes are rejected rather than guessed at.

Results are always returned as a sorted tuple of unique strings, so the output
does not depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "MAX_PATH_LENGTH",
    "MAX_SEGMENT_LENGTH",
    "PathGlobError",
    "GlobRule",
    "parse_rule",
    "match_glob",
    "path_glob",
]

MAX_PATH_LENGTH = 4096
MAX_SEGMENT_LENGTH = 255

_RECURSIVE = "**"
_NEGATION_PREFIX = "!"
_SEGMENT_SEPARATOR = "/"
_DOT = "."
_DOTDOT = ".."
_GLOB_CHARS = frozenset("*?[")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, rules or arguments of the wrong type."""


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern with a flag saying whether it negates earlier matches.

    ``pattern`` is the pattern body without the leading ``!``.  Construction
    validates both fields, so an instance always holds a usable pattern.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _check_pattern(self.pattern)
        if type(self.negated) is not bool:
            raise PathGlobError("negated must be a bool")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` marks a negation."""
    if type(text) is not str:
        raise PathGlobError(f"rule must be a str, not {type(text).__name__}")
    if text.startswith(_NEGATION_PREFIX):
        return GlobRule(text[len(_NEGATION_PREFIX):], negated=True)
    return GlobRule(text, negated=False)


def match_glob(pattern: str, path: str) -> bool:
    """Return whether the relative ``path`` matches ``pattern``.

    ``pattern`` is taken literally: a leading ``!`` is not a negation here.
    Use :func:`parse_rule` or :func:`path_glob` for negation rules.
    """
    _check_pattern(pattern)
    _check_path(path)
    return _match_segments(pattern.split(_SEGMENT_SEPARATOR), path.split(_SEGMENT_SEPARATOR))


def path_glob(rules: Sequence[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` selected by the ordered ``rules``.

    Each rule is a pattern string (``"!"``-prefixed for negation) or a
    :class:`GlobRule`.  For every path the last matching rule decides: a
    positive rule selects it and a negated rule deselects it.  Paths that no
    rule matches are not selected, and an empty rule sequence selects nothing.

    Raises :class:`PathGlobError` for any malformed rule or path, and when
    ``rules`` is not a list or tuple or ``paths`` is not an iterable of strings.
    """
    if not isinstance(rules, (list, tuple)):
        raise PathGlobError("rules must be a list or tuple of rules")
    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            # Re-check: a GlobRule can be built without running __post_init__.
            GlobRule(rule.pattern, rule.negated)
            parsed.append(rule)
        elif type(rule) is str:
            parsed.append(parse_rule(rule))
        else:
            raise PathGlobError(f"rule must be a str or GlobRule, not {type(rule).__name__}")

    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of str, not a single string")
    unique: set[str] = set()
    for path in paths:
        _check_path(path)
        unique.add(path)

    compiled = [(rule.pattern.split(_SEGMENT_SEPARATOR), rule.negated) for rule in parsed]
    selected: list[str] = []
    for path in sorted(unique):
        segments = path.split(_SEGMENT_SEPARATOR)
        decision = False
        for pattern_segments, negated in compiled:
            if _match_segments(pattern_segments, segments):
                decision = not negated
        if decision:
            selected.append(path)
    return tuple(selected)


def _check_pattern(pattern: object) -> None:
    if type(pattern) is not str:
        raise PathGlobError(f"pattern must be a str, not {type(pattern).__name__}")
    _check_relative(pattern, "pattern")
    for segment in pattern.split(_SEGMENT_SEPARATOR):
        _check_segment(segment, "pattern")
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole path segment in pattern {pattern!r}")
        if segment != _RECURSIVE:
            _check_brackets(segment, pattern)


def _check_path(path: object) -> None:
    if type(path) is not str:
        raise PathGlobError(f"path must be a str, not {type(path).__name__}")
    _check_relative(path, "path")
    for segment in path.split(_SEGMENT_SEPARATOR):
        _check_segment(segment, "path")
        # Glob syntax is only meaningful in patterns; a path names real entries.
        if segment == _RECURSIVE or any(char in _GLOB_CHARS for char in segment):
            raise PathGlobError(f"path must not contain glob syntax: {path!r}")


def _check_relative(value: str, kind: str) -> None:
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if len(value) > MAX_PATH_LENGTH:
        raise PathGlobError(f"{kind} is longer than {MAX_PATH_LENGTH} characters")
    if value.startswith(_SEGMENT_SEPARATOR):
        raise PathGlobError(f"{kind} must be relative, not absolute: {value!r}")
    for char in value:
        if ord(char) < 32 or ord(char) == 127:
            raise PathGlobError(f"{kind} contains a control character: {value!r}")
        if char == "\\":
            raise PathGlobError(f"{kind} must use '/' separators only: {value!r}")


def _check_segment(segment: str, kind: str) -> None:
    if segment == "":
        raise PathGlobError(f"{kind} has an empty segment (leading, trailing or doubled '/')")
    if segment in (_DOT, _DOTDOT):
        raise PathGlobError(f"{kind} must not contain '.' or '..' segments")
    if len(segment) > MAX_SEGMENT_LENGTH:
        raise PathGlobError(f"{kind} segment is longer than {MAX_SEGMENT_LENGTH} characters")


def _check_brackets(segment: str, pattern: str) -> None:
    """Reject ``[`` that is never closed; ``[]...]`` and ``[!]...]`` treat ``]`` literally."""
    index = 0
    length = len(segment)
    while index < length:
        if segment[index] != "[":
            index += 1
            continue
        start = index + 1
        if start < length and segment[start] == "!":
            start += 1
        if start < length and segment[start] == "]":
            start += 1
        close = segment.find("]", start)
        if close == -1:
            raise PathGlobError(f"unclosed '[' in pattern {pattern!r}")
        index = close + 1


def _segment_matches(pattern_segment: str, name: str) -> bool:
    if name.startswith(_DOT) and not pattern_segment.startswith(_DOT):
        return False
    return fnmatchcase(name, pattern_segment)


def _match_segments(pattern: list[str], path: list[str]) -> bool:
    """Match segment lists with an NFA-style set of reachable path offsets.

    Iterative, so long paths cannot exhaust the recursion limit.
    """
    total = len(path)
    states = {0}
    for pattern_segment in pattern:
        next_states: set[int] = set()
        if pattern_segment == _RECURSIVE:
            for offset in states:
                next_states.add(offset)
                cursor = offset
                while cursor < total and not path[cursor].startswith(_DOT):
                    cursor += 1
                    next_states.add(cursor)
        else:
            for offset in states:
                if offset < total and _segment_matches(pattern_segment, path[offset]):
                    next_states.add(offset + 1)
        states = next_states
        if not states:
            return False
    return total in states
