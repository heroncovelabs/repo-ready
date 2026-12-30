"""POSIX glob matching of relative paths with ``**`` and negation rules.

Patterns are matched against the whole path, one ``/``-separated segment at a
time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character, and ``[...]`` matches one character from a class (``[!...]`` or
  ``[^...]`` negates it, ``a-z`` is a range, a leading ``]`` is literal).
* A segment that is exactly ``**`` matches zero or more whole segments;
  ``**`` anywhere else is rejected.
* ``\\`` escapes the next character.
* As in POSIX, a segment starting with ``.`` is only matched by a pattern
  segment that starts with a literal ``.``; wildcards and ``**`` skip it.

A rule list (:func:`parse_rules`) is evaluated in order and the last matching
rule wins: a plain rule selects a path and a ``!``-prefixed rule deselects it.
:func:`filter_paths` returns the selected paths deduplicated and sorted
segment by segment, so results are deterministic regardless of input order.

Patterns and paths must be relative, non-empty and free of control
characters, empty segments and ``.``/``..`` segments; anything else raises
:class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class _Segment:
    """One compiled pattern segment."""

    regex: re.Pattern[str] | None
    literal_dot: bool = False

    @property
    def recursive(self) -> bool:
        return self.regex is None

    def matches(self, name: str) -> bool:
        if name.startswith(".") and not self.literal_dot:
            return False
        return self.regex is not None and self.regex.fullmatch(name) is not None


_RECURSIVE_SEGMENT = _Segment(regex=None)


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool
    segments: tuple[_Segment, ...] = field(repr=False, compare=False)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring ``negated``."""
        return _match_segments(self.segments, validate_path(path).split("/"))


def parse_rule(text: str) -> GlobRule:
    """Compile one rule; a leading ``!`` marks it as a negation."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    pattern = text[1:] if negated else text
    _check_relative(pattern, "pattern")
    segments = tuple(_compile_segment(part) for part in pattern.split("/"))
    return GlobRule(pattern=pattern, negated=negated, segments=segments)


def parse_rules(rules: Sequence[str]) -> tuple[GlobRule, ...]:
    """Compile an ordered rule list given as a list or tuple of strings."""
    _check_sequence(rules, "rules")
    compiled = []
    for index, text in enumerate(rules):
        try:
            compiled.append(parse_rule(text))
        except GlobError as exc:
            raise GlobError(f"rules[{index}]: {exc}") from None
    return tuple(compiled)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    _check_relative(path, "path")
    return path


def match_path(rules: Sequence[str], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a positive rule."""
    return _selected(parse_rules(rules), validate_path(path))


def filter_paths(rules: Sequence[str], paths: Sequence[str]) -> tuple[str, ...]:
    """Return the selected ``paths``, deduplicated and sorted by segment."""
    compiled = parse_rules(rules)
    _check_sequence(paths, "paths")
    selected = set()
    for index, path in enumerate(paths):
        try:
            validate_path(path)
        except GlobError as exc:
            raise GlobError(f"paths[{index}]: {exc}") from None
        if _selected(compiled, path):
            selected.add(path)
    return tuple(sorted(selected, key=lambda p: p.split("/")))


def _selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    parts = path.split("/")
    result = False
    for rule in rules:
        if _match_segments(rule.segments, parts):
            result = not rule.negated
    return result


def _match_segments(segments: tuple[_Segment, ...], parts: list[str]) -> bool:
    # Track every index into ``parts`` reachable after each pattern segment.
    reachable = {0}
    for segment in segments:
        following = set()
        for start in reachable:
            if segment.recursive:
                following.add(start)
                end = start
                while end < len(parts) and not parts[end].startswith("."):
                    end += 1
                    following.add(end)
            elif start < len(parts) and segment.matches(parts[start]):
                following.add(start + 1)
        if not following:
            return False
        reachable = following
    return len(parts) in reachable


def _check_sequence(value: object, label: str) -> None:
    if not isinstance(value, (list, tuple)):
        raise GlobError(f"{label} must be a list or tuple, got {type(value).__name__}")


def _check_relative(value: str, label: str) -> None:
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} must not contain control characters")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    for part in value.split("/"):
        if not part:
            raise GlobError(f"{label} has an empty segment: {value!r}")
        if part in _TRAVERSAL:
            raise GlobError(f"{label} must not contain '.' or '..' segments: {value!r}")


def _compile_segment(segment: str) -> _Segment:
    if segment == _RECURSIVE:
        return _RECURSIVE_SEGMENT
    regex: list[str] = []
    literal: list[str] | None = []  # None once a wildcard is seen
    index = 0
    previous_star = False
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if previous_star:
                raise GlobError(f"'**' must be a whole path segment: {segment!r}")
            regex.append("[^/]*")
            literal = None
            index += 1
            previous_star = True
            continue
        if char == "?":
            regex.append("[^/]")
            literal = None
            index += 1
        elif char == "[":
            char_class, index = _parse_class(segment, index)
            regex.append(char_class)
            literal = None
        else:
            if char == "\\":
                if index + 1 == len(segment):
                    raise GlobError(f"trailing escape in segment: {segment!r}")
                index += 1
                char = segment[index]
            regex.append(re.escape(char))
            if literal is not None:
                literal.append(char)
            index += 1
        previous_star = False
    if literal is not None and "".join(literal) in _TRAVERSAL:
        raise GlobError(f"pattern must not contain '.' or '..' segments: {segment!r}")
    literal_dot = segment.startswith(".") or segment.startswith("\\.")
    return _Segment(regex=re.compile("".join(regex)), literal_dot=literal_dot)


def _parse_class(segment: str, start: int) -> tuple[str, int]:
    """Translate the ``[...]`` class at ``start``; return regex and next index."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"unterminated character class in segment: {segment!r}")
        if segment[index] == "]" and not first:
            break
        first = False
        low, index = _class_char(segment, index)
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _class_char(segment, index + 1)
            if low > high:
                raise GlobError(f"invalid range {low!r}-{high!r} in segment: {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    return f"[{'^' if negate else ''}{''.join(items)}]", index + 1


def _class_char(segment: str, index: int) -> tuple[str, int]:
    if segment[index] == "\\":
        if index + 1 == len(segment):
            raise GlobError(f"trailing escape in segment: {segment!r}")
        index += 1
    return segment[index], index + 1
