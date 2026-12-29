"""POSIX glob matching for repository-relative paths (variant d29a-152).

Patterns are matched one ``/``-separated segment at a time: ``*`` matches any
run of characters, ``?`` matches one character and ``[...]`` matches one
character from a bracket expression (``[!...]`` negates it, ``a-z`` is a
range).  None of them cross ``/``.  A segment that is exactly ``**`` matches
zero or more whole segments.  Following POSIX, a segment that starts with
``.`` is only matched by a pattern segment that starts with a literal ``.``;
``**`` never descends into such segments.

A rule written as ``!pattern`` (see :func:`parse_rule`) is a negation.
:func:`filter_paths` applies rules in order and the last matching rule wins,
so a later negation excludes paths an earlier rule included.  Results are
de-duplicated and sorted segment by segment, independent of input order.

Patterns and paths must be relative and may not contain ``..`` or ``.``
segments, empty segments, backslashes, control characters or surrounding
whitespace; violations raise :class:`GlobError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_LENGTH = 4096
_GLOBSTAR = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class _Segment:
    text: str
    regex: re.Pattern[str] | None  # ``None`` for a ``**`` segment

    def matches(self, name: str) -> bool:
        if self.regex is None:
            return not name.startswith(".")
        if name.startswith(".") and not self.text.startswith("."):
            return False
        return self.regex.fullmatch(name) is not None


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated.

    ``pattern`` never carries the ``!`` prefix; negation is ``negated``.
    """

    pattern: str
    negated: bool = False
    _segments: tuple[_Segment, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        _check_text(self.pattern, "pattern")
        if self.pattern.startswith(_NEGATION):
            raise GlobError(f"pattern must not start with '!': {self.pattern!r}")
        segments = tuple(
            _compile_segment(part, self.pattern) for part in _split(self.pattern, "pattern")
        )
        object.__setattr__(self, "_segments", segments)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring ``negated``."""
        return _match(self._segments, _split(validate_path(path), "path"))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    _check_text(text, "rule")
    if text.startswith(_NEGATION):
        return GlobRule(text[1:], negated=True)
    return GlobRule(text)


def parse_rules(lines: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every entry of ``lines`` with :func:`parse_rule`, keeping order."""
    return tuple(parse_rule(line) for line in _iter_items(lines, "rules"))


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    _check_text(path, "path")
    _split(path, "path")
    return path


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def filter_paths(
    rules: Iterable[GlobRule | str], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the distinct ``paths`` selected by ``rules``, sorted.

    String rules are parsed with :func:`parse_rule`.  A path is selected when
    the last rule matching it is not negated; with no rules nothing is.
    """
    compiled = tuple(_coerce_rule(rule) for rule in _iter_items(rules, "rules"))
    unique = {validate_path(path) for path in _iter_items(paths, "paths")}
    selected = (path for path in unique if _selected(compiled, path))
    return tuple(sorted(selected, key=_sort_key))


def _iter_items(values: Iterable, name: str) -> list:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{name} must be an iterable of items, not a single string")
    try:
        return list(values)
    except TypeError:
        raise GlobError(f"{name} must be iterable, got {type(values).__name__}") from None


def _coerce_rule(rule: GlobRule | str) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise GlobError(f"rule must be a GlobRule or string, got {type(rule).__name__}")


def _check_text(text: str, name: str) -> None:
    if not isinstance(text, str):
        raise GlobError(f"{name} must be a string, got {type(text).__name__}")
    if not text:
        raise GlobError(f"{name} must be a non-empty string")
    if len(text) > MAX_LENGTH:
        raise GlobError(f"{name} exceeds {MAX_LENGTH} characters")
    if any(unicodedata.category(char) == "Cc" for char in text):
        raise GlobError(f"{name} must not contain control characters: {text!r}")
    if text != text.strip():
        raise GlobError(f"{name} must not have surrounding whitespace: {text!r}")
    if "\\" in text:
        raise GlobError(f"{name} must not contain backslashes: {text!r}")


def _split(text: str, name: str) -> tuple[str, ...]:
    if text.startswith("/"):
        raise GlobError(f"{name} must be relative: {text!r}")
    parts = tuple(text.split("/"))
    if "" in parts:
        raise GlobError(f"{name} must not contain empty segments: {text!r}")
    if "." in parts or ".." in parts:
        raise GlobError(f"{name} must not contain '.' or '..' segments: {text!r}")
    return parts


def _compile_segment(segment: str, pattern: str) -> _Segment:
    if segment == _GLOBSTAR:
        return _Segment(segment, None)
    if _GLOBSTAR in segment:
        raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "[":
            expression, index = _compile_bracket(segment, index + 1, pattern)
            parts.append(expression)
            continue
        if char == "*":
            parts.append(".*")
        elif char == "?":
            parts.append(".")
        else:
            parts.append(re.escape(char))
        index += 1
    return _Segment(segment, re.compile("".join(parts), re.DOTALL))


def _compile_bracket(segment: str, index: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression starting after ``[`` at ``index``."""
    negated = index < len(segment) and segment[index] == "!"
    if negated:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise GlobError(f"unclosed '[' in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and items:
            break
        if char == "[":
            raise GlobError(f"nested '[' is not supported: {pattern!r}")
        if index + 2 < len(segment) and segment[index + 1] == "-" and segment[index + 2] != "]":
            end = segment[index + 2]
            if end == "[":
                raise GlobError(f"nested '[' is not supported: {pattern!r}")
            if end < char:
                raise GlobError(f"reversed range {char}-{end} in pattern: {pattern!r}")
            items.append(f"{re.escape(char)}-{re.escape(end)}")
            index += 3
        else:
            items.append(re.escape(char))
            index += 1
    body = "".join(items)
    return (f"[^{body}]" if negated else f"[{body}]"), index + 1


def _advance(states: set[int], segments: tuple[_Segment, ...]) -> set[int]:
    # ``**`` may match zero segments, so it can be skipped without consuming.
    closed = set(states)
    pending = list(states)
    while pending:
        state = pending.pop()
        if state < len(segments) and segments[state].regex is None and state + 1 not in closed:
            closed.add(state + 1)
            pending.append(state + 1)
    return closed


def _match(segments: tuple[_Segment, ...], names: tuple[str, ...]) -> bool:
    states = _advance({0}, segments)
    for name in names:
        consumed: set[int] = set()
        for state in states:
            if state == len(segments) or not segments[state].matches(name):
                continue
            consumed.add(state if segments[state].regex is None else state + 1)
        states = _advance(consumed, segments)
        if not states:
            return False
    return len(segments) in states


def _selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    names = _split(path, "path")
    for rule in reversed(rules):
        if _match(rule._segments, names):
            return not rule.negated
    return False


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))
