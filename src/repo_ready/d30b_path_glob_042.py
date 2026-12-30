"""POSIX path glob matching with ``**``, negation rules and traversal rejection.

Patterns and paths are relative POSIX paths made of non-empty ``/``-separated
segments.  Within a segment, ``*`` matches any run of characters, ``?`` matches
one character, ``[...]`` matches one character from a set (``[!...]`` or
``[^...]`` negates it) and ``\\`` escapes the next character; none of these
ever match ``/``.  A segment that is exactly ``**`` matches zero or more whole
segments, except at the end of a pattern where it matches one or more
(``src/**`` selects everything below ``src`` but not ``src`` itself).

A rule prefixed with ``!`` is a negation.  Rules are evaluated in order and the
last rule that matches a path decides: a path is selected when that rule is
not negated, and unselected when no rule matches at all.

Absolute paths, ``.`` and ``..`` segments, empty segments, trailing slashes
and control characters are rejected with :class:`PathGlobError` for both
patterns and paths.  :func:`filter_paths` returns de-duplicated matches sorted
segment by segment, so results do not depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_SEGMENT = "[^/]+"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """One glob rule; ``pattern`` is validated and compiled at construction."""

    pattern: str
    negated: bool = False
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` (validated first) matches this rule's pattern."""
        return self.regex.fullmatch(validate_path(path)) is not None


def _split_segments(value: object, label: str) -> list[str]:
    if not isinstance(value, str):
        raise PathGlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise PathGlobError(f"{label} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{label} must be relative: {value!r}")
    segments = value.split("/")
    if "" in segments:
        raise PathGlobError(f"{label} must not contain empty segments: {value!r}")
    if ".." in segments:
        raise PathGlobError(f"{label} must not traverse with '..': {value!r}")
    if "." in segments:
        raise PathGlobError(f"{label} must not contain '.' segments: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    _split_segments(path, "path")
    return path  # type: ignore[return-value]


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` starting at ``segment[start]``; return regex and end index."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise PathGlobError(f"unclosed '[' in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise PathGlobError(f"dangling escape in pattern: {pattern!r}")
            char = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high = segment[index + 1]
            index += 2
            if high == "\\":
                if index >= len(segment):
                    raise PathGlobError(f"dangling escape in pattern: {pattern!r}")
                high = segment[index]
                index += 1
            if high < char:
                raise PathGlobError(f"reversed range {char}-{high} in pattern: {pattern!r}")
            members.append(f"{re.escape(char)}-{re.escape(high)}")
        else:
            members.append(re.escape(char))
    body = "".join(members)
    # A range such as ``[.-0]`` spans ``/``, so positive sets must exclude it explicitly.
    regex = f"[^/{body}]" if negated else f"(?!/)[{body}]"
    return regex, index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    if _RECURSIVE in segment:
        raise PathGlobError(f"'**' must be a whole segment in pattern: {pattern!r}")
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _translate_class(segment, index, pattern)
            parts.append(regex)
        elif char == "\\":
            if index + 1 >= len(segment):
                raise PathGlobError(f"dangling escape in pattern: {pattern!r}")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    return "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` (without ``!``) into a full-match regex."""
    segments = _split_segments(pattern, "pattern")
    collapsed: list[str] = []
    for segment in segments:
        if not (segment == _RECURSIVE and collapsed and collapsed[-1] == _RECURSIVE):
            collapsed.append(segment)
    if collapsed == [_RECURSIVE]:
        return re.compile(f"{_SEGMENT}(?:/{_SEGMENT})*")
    regex = ""
    separator = ""
    last = len(collapsed) - 1
    for position, segment in enumerate(collapsed):
        if segment != _RECURSIVE:
            regex += separator + _translate_segment(segment, pattern)
            separator = "/"
        elif position == 0:
            regex += f"(?:{_SEGMENT}/)*"
        elif position == last:
            regex += f"(?:/{_SEGMENT})+"
        else:
            regex += f"(?:/{_SEGMENT})*"
    return re.compile(regex)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    return GlobRule(pattern=text[1:] if negated else text, negated=negated)


def parse_rules(rules: Sequence[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse an ordered sequence of rule strings; :class:`GlobRule` items pass through."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PathGlobError("rules must be a sequence of strings or GlobRule objects")
    return tuple(rule if isinstance(rule, GlobRule) else parse_rule(rule) for rule in rules)


def _is_selected(path: str, rules: tuple[GlobRule, ...]) -> bool:
    for rule in reversed(rules):
        if rule.regex.fullmatch(path):
            return not rule.negated
    return False


def match_path(path: str, rules: Sequence[str | GlobRule]) -> bool:
    """Return whether ``path`` is selected by ``rules`` (last matching rule wins)."""
    return _is_selected(validate_path(path), parse_rules(rules))


def sort_key(path: str) -> tuple[str, ...]:
    """Deterministic ordering key: compare paths segment by segment."""
    return tuple(validate_path(path).split("/"))


def filter_paths(paths: Iterable[str], rules: Sequence[str | GlobRule]) -> tuple[str, ...]:
    """Return the distinct ``paths`` selected by ``rules``, sorted by :func:`sort_key`.

    Every path is validated, so one malformed entry rejects the whole call.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of strings")
    parsed = parse_rules(rules)
    candidates = {validate_path(path) for path in paths}
    selected = (path for path in candidates if _is_selected(path, parsed))
    return tuple(sorted(selected, key=sort_key))
