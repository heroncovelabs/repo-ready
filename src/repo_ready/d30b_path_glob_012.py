"""Stdlib-only POSIX glob matching for repository-relative paths (variant d30b-012).

Patterns and paths are slash-separated, relative, and normalized: no leading
``/``, no empty, ``.`` or ``..`` segments, no trailing ``/``, no NUL characters.
Any violation raises :class:`PathGlobError`.

Pattern syntax, matched one segment at a time:

* ``*`` matches any run of characters within one segment (never ``/``).
* ``?`` matches exactly one character within one segment.
* ``[...]`` matches one character from a set; ``[!...]`` negates the set.
  An unclosed or empty set is an error.
* A segment that is exactly ``**`` matches zero or more whole segments.
  ``**`` embedded in a longer segment is an error.

Negation follows gitignore-style ordering: rules are applied in sequence and
the last rule that matches a path decides whether it is selected.  A path that
no rule matches is not selected.

Results are de-duplicated and returned as a sorted tuple, so output is the same
for any input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "select_paths",
    "validate_path",
    "validate_pattern",
]

_RECURSIVE = "**"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, rules, or argument types."""


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise PathGlobError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must be non-empty")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    return value


def _check_segments(text: str, what: str) -> list[str]:
    if text.startswith("/"):
        raise PathGlobError(f"{what} must be relative, not absolute: {text!r}")
    if text.endswith("/"):
        raise PathGlobError(f"{what} must not end with '/': {text!r}")
    segments = text.split("/")
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} contains an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {text!r}")
    return segments


def _check_brackets(segment: str, text: str) -> None:
    i = 0
    n = len(segment)
    while i < n:
        if segment[i] == "[":
            j = i + 1
            if j < n and segment[j] == "!":
                j += 1
            # A ']' right after the opening bracket (or '[!') is a literal member.
            if j < n and segment[j] == "]":
                j += 1
            close = segment.find("]", j)
            if close == -1:
                raise PathGlobError(f"unclosed '[' in pattern: {text!r}")
            i = close + 1
        else:
            i += 1


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalized relative POSIX path, else raise."""
    text = _check_text(path, "path")
    _check_segments(text, "path")
    return text


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob pattern, else raise."""
    text = _check_text(pattern, "pattern")
    if text.startswith("!"):
        raise PathGlobError(f"pattern must not start with '!': {text!r}")
    for segment in _check_segments(text, "pattern"):
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole path segment: {text!r}")
        if segment != _RECURSIVE:
            _check_brackets(segment, text)
    return text


@dataclass(frozen=True)
class GlobRule:
    """One pattern plus whether a match includes (``negated=False``) or excludes."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if type(self.negated) is not bool:
            raise PathGlobError(f"negated must be a bool, not {type(self.negated).__name__}")


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if type(text) is not str:
        raise PathGlobError(f"rule must be a str, not {type(text).__name__}")
    if text.startswith("!"):
        return GlobRule(text[1:], negated=True)
    return GlobRule(text, negated=False)


@lru_cache(maxsize=4096)
def _match_segments(patterns: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    if not patterns:
        return not segments
    head = patterns[0]
    if head == _RECURSIVE:
        return any(_match_segments(patterns[1:], segments[i:]) for i in range(len(segments) + 1))
    if not segments:
        return False
    return fnmatchcase(segments[0], head) and _match_segments(patterns[1:], segments[1:])


def match_path(pattern: object, path: object) -> bool:
    """Return True when the normalized ``path`` matches the glob ``pattern``."""
    pattern_text = validate_pattern(pattern)
    path_text = validate_path(path)
    return _match_segments(tuple(pattern_text.split("/")), tuple(path_text.split("/")))


def _coerce_rules(rules: object) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PathGlobError(f"rules must be a list or tuple, not {type(rules).__name__}")
    result: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            result.append(item)
        elif type(item) is str:
            result.append(parse_rule(item))
        else:
            raise PathGlobError(f"rule must be a GlobRule or str, not {type(item).__name__}")
    return tuple(result)


def select_paths(rules: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``rules``.

    ``rules`` is a list/tuple of :class:`GlobRule` or ``"!"``-prefixed strings.
    Each path is checked against every rule; the last matching rule decides.
    Paths no rule matches are omitted.
    """
    compiled = _coerce_rules(rules)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError(f"paths must be an iterable of str, not {type(paths).__name__}")
    candidates = {validate_path(path) for path in paths}
    selected = []
    for path in candidates:
        decision = False
        segments = tuple(path.split("/"))
        for rule in compiled:
            if _match_segments(tuple(rule.pattern.split("/")), segments):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(sorted(selected))
