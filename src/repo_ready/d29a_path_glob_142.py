"""POSIX path globbing with ``**``, negation, traversal rejection and sorting.

Patterns and paths are plain ``str`` values using ``/`` as the separator.
Both are validated strictly; malformed input raises :class:`PathGlobError`
(a :class:`ValueError`) instead of being silently ignored.

Pattern syntax, matched one path segment at a time:

* ``*`` matches any run of characters inside one segment (never ``/``).
* ``?`` matches exactly one character inside one segment.
* ``[abc]``, ``[a-z]``, ``[!abc]`` and ``[^abc]`` match one character from
  (or outside) the set.  A ``[`` without a closing ``]`` is an error.
* A segment that is exactly ``**`` matches zero or more whole segments.
  ``**`` mixed with other characters in a segment is an error.

Rules are applied in order and the last matching rule decides: a plain rule
includes matching paths, a rule written with a leading ``!`` excludes them.
Paths that no rule matches are not returned.  Names starting with ``.`` are
not special and are matched like any other name.

Paths are rejected when they are empty, absolute, contain a backslash, a NUL
or other control character, contain an empty, ``.`` or ``..`` segment, or end
with ``/``.  This keeps every accepted path inside the root it is resolved
against.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_pattern",
    "parse_rule",
    "path_glob",
    "validate_path",
    "validate_pattern",
]

MAX_LENGTH = 4096
_NEGATION = "!"
_RECURSIVE = "**"
_SEPARATOR = "/"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, rules or argument types."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern that either includes or excludes matches.

    ``pattern`` is stored without any leading ``!``; ``negated`` records it.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.negated) is not bool:
            raise PathGlobError("negated must be a bool")
        validate_pattern(self.pattern)


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise PathGlobError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{what} is longer than {MAX_LENGTH} characters")
    for ch in value:
        if ch == "\\":
            raise PathGlobError(f"{what} must use '/' only, found backslash: {value!r}")
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathGlobError(f"{what} contains a control character: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative, found {value!r}")
    if value.endswith(_SEPARATOR):
        raise PathGlobError(f"{what} must not end with '/': {value!r}")
    return value


def _segments(value: str, what: str) -> tuple[str, ...]:
    segments = tuple(value.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` if it is a safe relative POSIX path, else raise."""
    value = _check_text(path, "path")
    _segments(value, "path")
    return value


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob, else raise."""
    value = _check_text(pattern, "pattern")
    if value.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not carry '!' here, use parse_rule: {value!r}")
    for segment in _segments(value, "pattern"):
        _segment_regex(segment)
    return value


@lru_cache(maxsize=1024)
def _segment_regex(segment: str) -> re.Pattern[str]:
    """Compile one non-``**`` segment; raises :class:`PathGlobError`."""
    if _RECURSIVE in segment:
        if segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole path segment: {segment!r}")
        return re.compile("")  # never used directly; see _match_segments
    parts: list[str] = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        if ch == "*":
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        elif ch == "[":
            end = segment.find("]", i + 2)
            if end == -1:
                raise PathGlobError(f"unclosed '[' in pattern segment: {segment!r}")
            body = segment[i + 1 : end]
            negate = body[:1] in ("!", "^")
            if negate:
                body = body[1:]
            if not body:
                raise PathGlobError(f"empty character class in pattern segment: {segment!r}")
            members = "".join("-" if c == "-" else re.escape(c) for c in body)
            parts.append(("[^/" + members + "]") if negate else ("[" + members + "]"))
            i = end + 1
            continue
        else:
            parts.append(re.escape(ch))
        i += 1
    try:
        return re.compile("".join(parts))
    except re.error as exc:
        raise PathGlobError(f"invalid character class in {segment!r}: {exc}") from exc


def _match_segments(patterns: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def solve(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(patterns):
            result = j == len(segments)
        elif patterns[i] == _RECURSIVE:
            result = any(solve(i + 1, k) for k in range(j, len(segments) + 1))
        elif j == len(segments):
            result = False
        else:
            regex = _segment_regex(patterns[i])
            result = regex.fullmatch(segments[j]) is not None and solve(i + 1, j + 1)
        memo[key] = result
        return result

    return solve(0, 0)


def match_pattern(pattern: str, path: str) -> bool:
    """Return whether the validated ``path`` matches the validated ``pattern``."""
    pattern_value = validate_pattern(pattern)
    path_value = validate_path(path)
    return _match_segments(
        tuple(pattern_value.split(_SEPARATOR)), tuple(path_value.split(_SEPARATOR))
    )


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if type(text) is not str:
        raise PathGlobError(f"rule must be a str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    if not body:
        raise PathGlobError("rule must name a pattern after '!'")
    return GlobRule(pattern=body, negated=negated)


def _as_rules(rules: object) -> tuple[GlobRule, ...]:
    if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes, bytearray)):
        raise PathGlobError("rules must be a list or tuple")
    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            parsed.append(rule)
        else:
            parsed.append(parse_rule(rule))
    return tuple(parsed)


def path_glob(rules: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    ``rules`` is a list or tuple whose items are pattern strings (``"!"``
    prefix negates) or :class:`GlobRule` objects.  For each path the last
    matching rule decides; unmatched paths are dropped.  Every path is
    validated, even one that no rule could select.
    """
    if not isinstance(paths, Sequence) or isinstance(paths, (str, bytes, bytearray)):
        raise PathGlobError("paths must be a list or tuple")
    parsed_rules = _as_rules(rules)
    compiled = [
        (tuple(rule.pattern.split(_SEPARATOR)), rule.negated) for rule in parsed_rules
    ]
    selected: set[str] = set()
    for raw in paths:
        path = validate_path(raw)
        segments = tuple(path.split(_SEPARATOR))
        decision: bool | None = None
        for patterns, negated in compiled:
            if _match_segments(patterns, segments):
                decision = not negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected))
