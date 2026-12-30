"""POSIX glob matching for repository-relative paths (variant d30b-182).

A :class:`GlobPattern` is parsed from a string and matched one path segment at
a time:

* ``*`` matches any run of characters, ``?`` exactly one character and
  ``[...]`` one character from a set (``[!...]`` or ``[^...]`` negates it,
  ``a-z`` is a range and a ``]`` written first is a literal member).
* ``\\`` escapes the following character, so ``\\*`` matches a literal ``*``.
* A segment that is exactly ``**`` matches zero or more whole segments, so
  ``src/**`` also matches ``src`` itself.
* As in POSIX, a segment starting with ``.`` is only matched by a pattern
  segment that starts with a literal ``.``; ``**`` never descends into such
  segments.
* A leading ``!`` makes the pattern a negation rule (``\\!`` is a literal
  ``!``).

:func:`is_selected` applies an ordered list of rules where the last matching
rule wins, and :func:`filter_paths` returns the selected paths de-duplicated
and sorted segment by segment.  Paths and patterns are validated strictly:
absolute paths, ``.``/``..`` segments, empty segments, backslashes in paths
and control characters are rejected with :class:`GlobError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or arguments."""


class _Segment(NamedTuple):
    regex: re.Pattern[str]
    explicit_dot: bool


@dataclass(frozen=True)
class GlobPattern:
    """A parsed glob rule; invalid ``source`` raises :class:`GlobError`."""

    source: str
    negated: bool = field(init=False)
    _segments: tuple[_Segment | None, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source, str):
            raise GlobError(f"pattern must be a string, got {type(self.source).__name__}")
        _reject_control_characters(self.source, "pattern")
        negated = self.source.startswith(_NEGATION)
        body = self.source[1:] if negated else self.source
        if not body:
            raise GlobError(f"pattern must not be empty: {self.source!r}")
        if body.startswith("/"):
            raise GlobError(f"pattern must be relative: {self.source!r}")
        segments = tuple(_compile_segment(part, self.source) for part in body.split("/"))
        object.__setattr__(self, "negated", negated)
        object.__setattr__(self, "_segments", segments)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches, ignoring :attr:`negated`."""
        return _match_segments(self._segments, validate_path(path).split("/"))


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a clean repository-relative path.

    Raises :class:`GlobError` for non-strings, empty or absolute paths, empty,
    ``.`` or ``..`` segments, backslashes and control characters.
    """
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise GlobError("path must be a non-empty string")
    _reject_control_characters(path, "path")
    if "\\" in path:
        raise GlobError(f"path must use '/' separators only: {path!r}")
    if path.startswith("/"):
        raise GlobError(f"path must be relative: {path!r}")
    parts = path.split("/")
    if "" in parts:
        raise GlobError(f"path must not contain empty segments: {path!r}")
    if ".." in parts:
        raise GlobError(f"path must not traverse upwards: {path!r}")
    if "." in parts:
        raise GlobError(f"path must not contain '.' segments: {path!r}")
    return path


def parse_patterns(patterns: Iterable[str | GlobPattern]) -> tuple[GlobPattern, ...]:
    """Parse ``patterns`` in order, keeping existing :class:`GlobPattern` items."""
    if isinstance(patterns, str):
        raise GlobError("patterns must be an iterable of strings, not a string")
    try:
        items = list(patterns)
    except TypeError:
        raise GlobError("patterns must be an iterable of strings") from None
    return tuple(item if isinstance(item, GlobPattern) else GlobPattern(item) for item in items)


def is_selected(path: str, patterns: Iterable[str | GlobPattern]) -> bool:
    """Return whether the last rule matching ``path`` is a non-negated one.

    A path matched by no rule is not selected, so negation rules only exclude
    paths that an earlier rule included.
    """
    return _is_selected(validate_path(path), parse_patterns(patterns))


def filter_paths(
    paths: Iterable[str], patterns: Iterable[str | GlobPattern]
) -> tuple[str, ...]:
    """Return the selected ``paths``, de-duplicated and deterministically sorted.

    Paths are ordered by their segment tuples, so ``a/b`` sorts before ``a-b``
    and the result is independent of input order.
    """
    if isinstance(paths, str):
        raise GlobError("paths must be an iterable of strings, not a string")
    try:
        candidates = {validate_path(path) for path in paths}
    except TypeError:
        raise GlobError("paths must be an iterable of strings") from None
    rules = parse_patterns(patterns)
    selected = (path for path in candidates if _is_selected(path, rules))
    return tuple(sorted(selected, key=_sort_key))


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _is_selected(path: str, rules: tuple[GlobPattern, ...]) -> bool:
    parts = path.split("/")
    for rule in reversed(rules):
        if _match_segments(rule._segments, parts):
            return not rule.negated
    return False


def _reject_control_characters(text: str, label: str) -> None:
    if any(unicodedata.category(char) == "Cc" for char in text):
        raise GlobError(f"{label} must not contain control characters: {text!r}")


def _compile_segment(segment: str, source: str) -> _Segment | None:
    if segment == _RECURSIVE:
        return None
    if not segment:
        raise GlobError(f"pattern must not contain empty segments: {source!r}")
    if segment in (".", ".."):
        raise GlobError(f"pattern must not contain {segment!r} segments: {source!r}")
    explicit_dot = segment.startswith(".") or segment.startswith("\\.")
    return _Segment(re.compile(_translate(segment, source)), explicit_dot)


def _translate(segment: str, source: str) -> str:
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise GlobError(f"pattern has a dangling escape: {source!r}")
            out.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            if segment.startswith("*", index + 1):
                raise GlobError(f"'**' must be a whole segment: {source!r}")
            out.append(".*")
            index += 1
        elif char == "?":
            out.append(".")
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index + 1, source)
            out.append(bracket)
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _translate_bracket(segment: str, index: int, source: str) -> tuple[str, int]:
    """Translate a ``[...]`` set starting after ``[``; return regex and next index."""
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"pattern has an unclosed '[': {source!r}")
        if segment[index] == "]" and not first:
            break
        first = False
        low, index = _bracket_char(segment, index, source)
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _bracket_char(segment, index + 1, source)
            if low > high:
                raise GlobError(f"pattern has a reversed range {low}-{high}: {source!r}")
            members.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            members.append(re.escape(low))
    return f"[{'^' if negated else ''}{''.join(members)}]", index + 1


def _bracket_char(segment: str, index: int, source: str) -> tuple[str, int]:
    if segment[index] == "\\":
        if index + 1 == len(segment):
            raise GlobError(f"pattern has a dangling escape: {source!r}")
        return segment[index + 1], index + 2
    return segment[index], index + 1


def _match_segments(segments: tuple[_Segment | None, ...], parts: list[str]) -> bool:
    # Track every path index reachable after consuming each pattern segment.
    states = {0}
    for segment in segments:
        reached: set[int] = set()
        if segment is None:
            for start in states:
                position = start
                reached.add(position)
                while position < len(parts) and not parts[position].startswith("."):
                    position += 1
                    reached.add(position)
        else:
            for position in states:
                if position < len(parts) and _segment_matches(segment, parts[position]):
                    reached.add(position + 1)
        if not reached:
            return False
        states = reached
    return len(parts) in states


def _segment_matches(segment: _Segment, name: str) -> bool:
    if name.startswith(".") and not segment.explicit_dot:
        return False
    return segment.regex.fullmatch(name) is not None
