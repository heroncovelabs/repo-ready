"""POSIX glob matching for relative paths, with ``**`` and negation rules.

Patterns and paths are relative POSIX paths made of non-empty ``/``-separated
segments.  Within a segment ``*`` matches any run of characters, ``?`` matches
one character and ``[...]`` matches one character from a set (``[!...]`` or
``[^...]`` negates it, ``a-z`` is a range); none of them ever match ``/``.  A
backslash makes the next character literal.  A segment that is exactly ``**``
matches zero or more segments, except as the last segment, where it matches
one or more (``src/**`` matches everything below ``src`` but not ``src``).

A rule prefixed with ``!`` is a negation.  :func:`select_paths` applies rules
in order and the last matching rule decides, so ``["**", "!*.tmp"]`` selects
every path except top-level ``.tmp`` files.  A literal leading ``!`` is
written ``\\!``.

Absolute paths, ``.`` and ``..`` segments, empty segments, backslashes in
paths and control characters are rejected with :class:`GlobError`, so a
pattern or path can never point outside the tree it is matched against.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_LENGTH = 4096
_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules exclude what they match."""

    pattern: str
    negated: bool = False
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether the validated ``path`` matches this rule's pattern."""
        return self.regex.fullmatch(validate_path(path)) is not None


def parse_rule(text: str) -> GlobRule:
    """Parse a rule string; a leading ``!`` marks a negation."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def parse_rules(rules: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse rule strings in order; an empty iterable yields no rules."""
    return tuple(parse_rule(rule) for rule in _strings(rules, "rules"))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def select_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Each path is checked against every rule in order and the last matching
    rule wins: a plain rule selects the path, a negated rule drops it.  Paths
    matched by no rule are not selected.  Results are sorted segment by
    segment, so ``a/b`` sorts before ``a-b`` regardless of input order.
    """
    parsed = parse_rules(rules)
    selected: set[str] = set()
    for path in _strings(paths, "paths"):
        validate_path(path)
        decision = False
        for rule in parsed:
            if rule.regex.fullmatch(path) is not None:
                decision = not rule.negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected, key=lambda path: path.split("/")))


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path."""
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    _check_common(path, "path")
    if "\\" in path:
        raise GlobError(f"path {path!r} must use '/' separators, not '\\'")
    return path


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a glob ``pattern`` into a regex to use with ``fullmatch``."""
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    _check_common(pattern, "pattern")
    segments = pattern.split("/")
    last = len(segments) - 1
    parts: list[str] = []
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            parts.append("[^/]+(?:/[^/]+)*" if index == last else "(?:[^/]+/)*")
        else:
            parts.append(_translate_segment(segment, pattern))
            if index != last:
                parts.append("/")
    return re.compile("".join(parts), re.DOTALL)


def _strings(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{name} must be an iterable of strings, not a single string")
    try:
        return tuple(values)
    except TypeError:
        raise GlobError(f"{name} must be an iterable of strings") from None


def _check_common(text: str, name: str) -> None:
    if not text:
        raise GlobError(f"{name} must not be empty")
    if len(text) > MAX_LENGTH:
        raise GlobError(f"{name} is longer than {MAX_LENGTH} characters")
    if any(ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F for char in text):
        raise GlobError(f"{name} {text!r} contains control characters")
    if text.startswith("/"):
        raise GlobError(f"{name} {text!r} must be relative")
    for segment in text.split("/"):
        if not segment:
            raise GlobError(f"{name} {text!r} contains an empty segment")
        if segment in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"{name} {text!r} contains a {segment!r} segment")


def _translate_segment(segment: str, pattern: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        index += 1
        if char == "\\":
            if index == len(segment):
                raise GlobError(f"pattern {pattern!r} ends a segment with '\\'")
            parts.append(re.escape(segment[index]))
            index += 1
        elif char == "*":
            if index < len(segment) and segment[index] == "*":
                raise GlobError(f"pattern {pattern!r}: '**' must be a whole segment")
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            bracket, index = _translate_bracket(segment, index, pattern)
            parts.append(bracket)
        else:
            parts.append(re.escape(char))
    return "".join(parts)


def _translate_bracket(segment: str, index: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opened just before ``index``."""
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    chars: list[str] = []
    range_dashes: set[int] = set()
    while True:
        if index == len(segment):
            raise GlobError(f"pattern {pattern!r} has an unterminated '['")
        char = segment[index]
        index += 1
        if char == "]" and chars:
            break
        if char == "[" and index < len(segment) and segment[index] == ":":
            raise GlobError(f"pattern {pattern!r}: '[:class:]' is not supported")
        if char == "\\":
            if index == len(segment):
                raise GlobError(f"pattern {pattern!r} has an unterminated '['")
            char = segment[index]
            index += 1
        elif char == "-":
            range_dashes.add(len(chars))
        chars.append(char)
    items: list[str] = []
    position = 0
    while position < len(chars):
        low = chars[position]
        if position + 2 < len(chars) and position + 1 in range_dashes:
            high = chars[position + 2]
            if low > high:
                raise GlobError(f"pattern {pattern!r} has a reversed range {low}-{high}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            position += 3
        else:
            items.append(re.escape(low))
            position += 1
    body = "".join(items)
    # The lookahead keeps a range such as ``+-0`` from matching ``/``.
    return (f"[^/{body}]" if negated else f"(?!/)[{body}]"), index
