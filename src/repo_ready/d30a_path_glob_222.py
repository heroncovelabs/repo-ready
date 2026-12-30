"""POSIX glob matching for relative paths with ``**`` and negation rules.

Patterns are matched against whole relative POSIX paths, one segment at a
time: ``*`` matches any run of characters, ``?`` one character and
``[...]`` one character from a class (``[!...]`` or ``[^...]`` negates it);
none of them crosses ``/``.  A segment that is exactly ``**`` matches zero or
more whole segments.  As in POSIX ``glob``, a leading ``.`` in a segment is
only matched by a literal ``.``, so wildcards (including ``**``) skip hidden
names.  A backslash escapes the next character.

A rule starting with ``!`` is a negation.  Rules are applied in order and the
last rule that matches a path decides whether it is selected; a path no rule
matches is not selected.  :func:`filter_paths` returns the selected paths
de-duplicated and sorted segment by segment, so results are deterministic.

Malformed patterns and paths raise :class:`GlobError`, including absolute
paths, empty segments and ``.``/``..`` segments (traversal).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_HIDDEN_GUARD = r"(?!\.)"
_SEGMENT_CHAR = "[^/]"


class GlobError(ValueError):
    """Raised for malformed glob patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One parsed rule: a glob ``pattern`` that selects or, if ``negated``, excludes."""

    pattern: str
    negated: bool = False
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether the rule's pattern matches the validated ``path``."""
        return self.regex.fullmatch(validate_path(path)) is not None


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise GlobError(f"{label} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    return value


def _check_segments(value: str, label: str) -> list[str]:
    segments = value.split("/")
    for segment in segments:
        if not segment:
            raise GlobError(f"{label} must not contain empty segments: {value!r}")
        if segment in (".", ".."):
            raise GlobError(f"{label} must not contain {segment!r} segments: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a clean relative POSIX path.

    Raises :class:`GlobError` for non-strings, empty or absolute paths, empty
    segments, ``.``/``..`` segments and control characters.
    """
    text = _check_text(path, "path")
    _check_segments(text, "path")
    return text


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` class opening at ``segment[start]``.

    Returns the regex fragment and the index just past the closing ``]``.
    """
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"unterminated character class in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise GlobError(f"dangling escape in pattern: {pattern!r}")
            char = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            end = segment[index + 1]
            index += 2
            if end == "\\":
                if index >= len(segment):
                    raise GlobError(f"dangling escape in pattern: {pattern!r}")
                end = segment[index]
                index += 1
            if end < char:
                raise GlobError(f"invalid range {char}-{end} in pattern: {pattern!r}")
            items.append(f"{re.escape(char)}-{re.escape(end)}")
        else:
            items.append(re.escape(char))
    body = "".join(items)
    return (f"[^/{body}]" if negate else f"[{body}]"), index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if segment.startswith(_RECURSIVE, index):
            raise GlobError(f"'**' must be a whole path segment in pattern: {pattern!r}")
        if char == "*":
            parts.append(f"{_SEGMENT_CHAR}*")
            index += 1
        elif char == "?":
            parts.append(_SEGMENT_CHAR)
            index += 1
        elif char == "[":
            fragment, index = _translate_class(segment, index, pattern)
            parts.append(fragment)
        elif char == "\\":
            if index + 1 >= len(segment):
                raise GlobError(f"dangling escape in pattern: {pattern!r}")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    regex = "".join(parts)
    return regex if segment.startswith(("\\.", ".")) else _HIDDEN_GUARD + regex


def compile_pattern(pattern: object) -> re.Pattern[str]:
    """Compile a glob ``pattern`` (without a ``!`` prefix) to a full-path regex."""
    text = _check_text(pattern, "pattern")
    segments = _check_segments(text, "pattern")
    regex = ""
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment == _RECURSIVE:
            hidden_free = f"{_HIDDEN_GUARD}{_SEGMENT_CHAR}+"
            regex += f"(?:{hidden_free}(?:/{hidden_free})*)?" if last else f"(?:{hidden_free}/)*"
        else:
            regex += _translate_segment(segment, text) + ("" if last else "/")
    return re.compile(regex)


def parse_rule(rule: object) -> GlobRule:
    """Parse a rule string; a leading ``!`` marks a negation (escape it as ``\\!``)."""
    text = _check_text(rule, "rule")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def _as_items(values: object, label: str) -> tuple[object, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{label} must be a sequence of strings")
    return tuple(values)


def parse_rules(rules: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every rule in order; raises :class:`GlobError` on the first bad one."""
    return tuple(parse_rule(rule) for rule in _as_items(rules, "rules"))


def _select(path: str, rules: tuple[GlobRule, ...]) -> bool:
    selected = False
    for rule in rules:
        if rule.regex.fullmatch(path) is not None:
            selected = not rule.negated
    return selected


def match_path(path: str, rules: Iterable[str]) -> bool:
    """Return whether ``path`` is selected: the last matching rule decides."""
    return _select(validate_path(path), parse_rules(rules))


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Return validated ``paths`` de-duplicated and sorted segment by segment."""
    unique = {validate_path(path) for path in _as_items(paths, "paths")}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def filter_paths(paths: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    """Return the selected ``paths``, de-duplicated and deterministically sorted.

    Every path and rule is validated before any matching happens, so one
    malformed entry rejects the whole call.
    """
    parsed = parse_rules(rules)
    return tuple(path for path in sort_paths(paths) if _select(path, parsed))
