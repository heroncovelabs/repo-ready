"""POSIX glob matching for relative repository paths (variant d30b-232).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` matches one;
* ``[...]`` is a bracket expression with ranges (``a-z``), negation (``[!x]``
  or ``[^x]``) and POSIX classes (``[[:digit:]]``);
* ``\\`` escapes the next character;
* a segment that is exactly ``**`` matches zero or more whole segments.

Following POSIX, a leading ``.`` in a path segment is only matched by a
literal ``.`` in the pattern, so ``*`` and ``**`` never select hidden entries.

:func:`filter_paths` applies an ordered list of rules where a ``!`` prefix
negates a rule; the last rule matching a path decides whether it is selected.
Paths and patterns must be relative and normalized: absolute paths, empty
segments and ``.`` or ``..`` segments (traversal) raise :class:`GlobError`.
Results are de-duplicated and sorted segment by segment, so they never depend
on input order.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_PATH_LENGTH = 4096
NEGATION_PREFIX = "!"
_GLOBSTAR = "**"
_FORBIDDEN_SEGMENTS = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_CHAR_CLASSES = {
    "alnum": "a-zA-Z0-9",
    "alpha": "a-zA-Z",
    "blank": " \\t",
    "cntrl": "\\x00-\\x1f\\x7f",
    "digit": "0-9",
    "graph": "\\x21-\\x7e",
    "lower": "a-z",
    "print": "\\x20-\\x7e",
    "punct": re.escape(string.punctuation),
    "space": " \\t\\n\\r\\f\\v",
    "upper": "A-Z",
    "xdigit": "0-9A-Fa-f",
}


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


def _split_segments(value: object, kind: str) -> list[str]:
    """Validate ``value`` as a relative POSIX path and return its segments."""
    if not isinstance(value, str):
        raise GlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{kind} must not be empty")
    if len(value) > MAX_PATH_LENGTH:
        raise GlobError(f"{kind} exceeds {MAX_PATH_LENGTH} characters")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{kind} contains control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{kind} must be relative: {value!r}")
    segments = value.split("/")
    if "" in segments:
        raise GlobError(f"{kind} has an empty segment: {value!r}")
    if _FORBIDDEN_SEGMENTS.intersection(segments):
        raise GlobError(f"{kind} must not contain '.' or '..' segments: {value!r}")
    return segments


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative path, else raise."""
    _split_segments(path, "path")
    return path


def _read_char(segment: str, index: int) -> tuple[str, int]:
    """Read one possibly backslash-escaped character starting at ``index``."""
    if segment[index] != "\\":
        return segment[index], index + 1
    if index + 1 >= len(segment):
        raise GlobError(f"pattern segment ends with a dangling escape: {segment!r}")
    return segment[index + 1], index + 2


def _translate_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression opening at ``start`` into a regex class."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise GlobError(f"unclosed bracket expression in {segment!r}")
        if segment[index] == "]" and items:
            break
        if segment.startswith("[:", index):
            end = segment.find(":]", index + 2)
            name = segment[index + 2 : end] if end != -1 else ""
            if name not in _CHAR_CLASSES:
                raise GlobError(f"unknown character class in {segment!r}")
            items.append(_CHAR_CLASSES[name])
            index = end + 2
            continue
        low, index = _read_char(segment, index)
        if segment.startswith("-", index) and index + 1 < len(segment) and segment[index + 1] != "]":
            high, index = _read_char(segment, index + 1)
            if low > high:
                raise GlobError(f"reversed range {low}-{high} in {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    return f"[{'^' if negate else ''}{''.join(items)}]", index + 1


@dataclass(frozen=True)
class _Segment:
    regex: re.Pattern[str]
    explicit_dot: bool

    def matches(self, name: str) -> bool:
        if name.startswith(".") and not self.explicit_dot:
            return False
        return self.regex.fullmatch(name) is not None


def _compile_segment(segment: str) -> _Segment:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_GLOBSTAR, index):
                raise GlobError(f"'**' must be a whole path segment: {segment!r}")
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            translated, index = _translate_bracket(segment, index)
            parts.append(translated)
        else:
            literal, index = _read_char(segment, index)
            parts.append(re.escape(literal))
    explicit_dot = segment.startswith(".") or segment.startswith("\\.")
    return _Segment(re.compile("".join(parts)), explicit_dot)


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False
    _segments: tuple[_Segment | None, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        compiled = tuple(
            None if segment == _GLOBSTAR else _compile_segment(segment)
            for segment in _split_segments(self.pattern, "pattern")
        )
        object.__setattr__(self, "_segments", compiled)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        names = _split_segments(path, "path")
        segments = self._segments
        states = self._advance_globstars({0})
        for name in names:
            following: set[int] = set()
            for state in states:
                if state == len(segments):
                    continue
                segment = segments[state]
                if segment is None:
                    if not name.startswith("."):
                        following.add(state)
                elif segment.matches(name):
                    following.add(state + 1)
            if not following:
                return False
            states = self._advance_globstars(following)
        return len(segments) in states

    def _advance_globstars(self, states: set[int]) -> set[int]:
        """Add the states reachable by letting ``**`` match zero segments."""
        reachable = set(states)
        pending = list(states)
        while pending:
            state = pending.pop()
            if state < len(self._segments) and self._segments[state] is None and state + 1 not in reachable:
                reachable.add(state + 1)
                pending.append(state + 1)
        return reachable


def parse_rule(text: object) -> GlobRule:
    """Parse ``text`` into a rule; a leading ``!`` marks a negation."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith(NEGATION_PREFIX):
        return GlobRule(text[len(NEGATION_PREFIX) :], negated=True)
    return GlobRule(text)


def compile_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse an ordered collection of rule strings and/or :class:`GlobRule`."""
    if isinstance(rules, (str, bytes)):
        raise GlobError("rules must be a collection of rules, not a single string")
    return tuple(rule if isinstance(rule, GlobRule) else parse_rule(rule) for rule in rules)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the plain (non-negated) ``pattern``."""
    return GlobRule(pattern).matches(path)


def sort_paths(paths: Iterable[str]) -> list[str]:
    """Return validated, de-duplicated paths sorted segment by segment."""
    if isinstance(paths, (str, bytes)):
        raise GlobError("paths must be a collection of paths, not a single string")
    unique = {validate_path(path) for path in paths}
    return sorted(unique, key=lambda path: path.split("/"))


def filter_paths(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> list[str]:
    """Return the sorted paths selected by ``rules``; the last matching rule wins."""
    compiled = compile_rules(rules)
    selected: list[str] = []
    for path in sort_paths(paths):
        decision = False
        for rule in compiled:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return selected
