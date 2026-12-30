"""POSIX glob matching with ``**``, negation rules and deterministic output.

Patterns and paths are relative POSIX paths made of non-empty ``/``-separated
segments.  Inside a segment, ``*`` matches any run of characters, ``?`` one
character, ``[...]`` a bracket expression (``[!...]`` negates it, ``a-z`` is a
range, a leading ``]`` is literal) and ``\\`` escapes the next character.
None of these ever cross ``/``, and none match a leading ``.`` of a segment:
hidden names must be spelled out.  A segment that is exactly ``**`` matches
zero or more whole segments, so ``src/**`` also matches ``src`` itself.

A rule prefixed with ``!`` is a negation.  :func:`select_paths` applies the
rules in order and the last rule matching a path decides whether it is
selected.  Results are de-duplicated and sorted segment by segment.

Absolute paths, empty segments, ``.``/``..`` segments (path traversal),
control characters and malformed patterns raise :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class GlobError(ValueError):
    """Raised for malformed patterns or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A parsed glob rule; build instances with :func:`parse_rule`."""

    pattern: str
    negated: bool
    _segments: tuple[re.Pattern[str] | None, ...] = field(repr=False, compare=False)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        parts = validate_path(path).split("/")
        states = self._closure({0})
        for part in parts:
            advanced: set[int] = set()
            for index in states:
                if index == len(self._segments):
                    continue
                segment = self._segments[index]
                if segment is None:
                    if not part.startswith("."):
                        advanced.add(index)
                elif segment.fullmatch(part):
                    advanced.add(index + 1)
            states = self._closure(advanced)
        return len(self._segments) in states

    def _closure(self, states: set[int]) -> set[int]:
        """Add the states reachable by letting ``**`` match zero segments."""
        pending = list(states)
        while pending:
            index = pending.pop()
            if index < len(self._segments) and self._segments[index] is None:
                if index + 1 not in states:
                    states.add(index + 1)
                    pending.append(index + 1)
        return states


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise GlobError(f"{what} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative: {value!r}")
    if "" in value.split("/"):
        raise GlobError(f"{what} must not contain empty segments: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    text = _check_text(path, "path")
    if any(part in _TRAVERSAL_SEGMENTS for part in text.split("/")):
        raise GlobError(f"path must not contain '.' or '..' segments: {text!r}")
    return text


def _translate_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]``; return (regex, end)."""
    index = start + 1
    negated = index < len(segment) and segment[index] == "!"
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"unterminated bracket expression in segment {segment!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise GlobError(f"trailing backslash in segment {segment!r}")
            char = segment[index]
        low = char
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            index += 1
            high = segment[index]
            if high == "\\":
                index += 1
                if index >= len(segment):
                    raise GlobError(f"trailing backslash in segment {segment!r}")
                high = segment[index]
            index += 1
            if high < low:
                raise GlobError(f"reversed range {low!r}-{high!r} in segment {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    body = "".join(items)
    return (f"[^/{body}]" if negated else f"[{body}]"), index + 1


def _compile_segment(segment: str) -> re.Pattern[str] | None:
    """Compile one pattern segment; ``None`` stands for ``**``."""
    if segment == _RECURSIVE:
        return None
    parts: list[str] = []
    literal: list[str] = []
    has_wildcard = False
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 >= len(segment):
                raise GlobError(f"trailing backslash in segment {segment!r}")
            literal.append(segment[index + 1])
            parts.append(re.escape(segment[index + 1]))
            index += 2
            continue
        if char == "*":
            if segment[index + 1 : index + 2] == "*":
                raise GlobError(f"'**' must be a whole segment: {segment!r}")
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _translate_bracket(segment, index)
            parts.append(regex)
        else:
            literal.append(char)
            parts.append(re.escape(char))
            index += 1
            continue
        has_wildcard = True
    if not has_wildcard and "".join(literal) in _TRAVERSAL_SEGMENTS:
        raise GlobError(f"pattern must not contain '.' or '..' segments: {segment!r}")
    prefix = "(?!\\.)" if segment[0] in "*?[" else ""
    return re.compile(prefix + "".join(parts))


def parse_rule(rule: object) -> GlobRule:
    """Parse ``rule``; a leading ``!`` marks a negation."""
    if not isinstance(rule, str):
        raise TypeError(f"rule must be a string, not {type(rule).__name__}")
    negated = rule.startswith(_NEGATION)
    pattern = _check_text(rule[1:] if negated else rule, "pattern")
    segments = tuple(_compile_segment(segment) for segment in pattern.split("/"))
    return GlobRule(pattern=pattern, negated=negated, _segments=segments)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    rule = parse_rule(pattern)
    if rule.negated:
        raise GlobError(f"match_path does not accept negated patterns: {pattern!r}")
    return rule.matches(path)


def path_sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment (``a/b`` before ``a-b``)."""
    return tuple(path.split("/"))


def _check_iterable(values: object, what: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{what} must be an iterable of strings")
    return values


def select_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    Rules are applied in order and the last matching rule wins: a path is
    selected when that rule is not negated.  Paths no rule matches are
    dropped, so an empty rule list selects nothing.
    """
    parsed = tuple(parse_rule(rule) for rule in _check_iterable(rules, "rules"))
    checked = {validate_path(path) for path in _check_iterable(paths, "paths")}
    selected = []
    for path in checked:
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(sorted(selected, key=path_sort_key))
