"""Stdlib-only POSIX path glob matching with ``**``, negation and traversal checks.

Patterns and paths are relative POSIX paths separated by ``/``.

* ``*`` matches any run of characters inside one segment, ``?`` one character,
  and ``[...]`` / ``[!...]`` a character class.  None of them cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.  Inside
  a longer segment ``**`` behaves like ``*``.
* Matching is case-sensitive and dotfiles get no special treatment.
* Absolute paths, empty segments (``a//b``, trailing ``/``), ``.`` and ``..``
  segments, NUL characters and backslashes are rejected with
  :class:`PathGlobError`, in both patterns and paths.

Rules are evaluated in order and the last matching rule decides, as in
``.gitignore``: a path is selected when its last matching rule is positive, and
a path matched by no rule is not selected.  A string rule starting with ``!``
is negated.  Results are sorted by code point and de-duplicated.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "filter_paths",
    "match_path",
    "normalize_path",
    "parse_rule",
    "validate_pattern",
]

_RECURSIVE = "**"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\x00\\")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern with a ``negated`` flag."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    bad = _FORBIDDEN_CHARS.intersection(value)
    if bad:
        raise PathGlobError(f"{what} contains forbidden character {sorted(bad)[0]!r}")
    return value


def _check_segments(text: str, what: str, *, is_pattern: bool) -> tuple[str, ...]:
    if text.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative, got absolute {text!r}")
    if text.endswith(_SEPARATOR):
        raise PathGlobError(f"{what} must not end with '/': {text!r}")
    segments = tuple(text.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {text!r}")
        if is_pattern:
            _check_brackets(segment, text)
    return segments


def _check_brackets(segment: str, text: str) -> None:
    index = 0
    while index < len(segment):
        if segment[index] == "[":
            start = index + 1
            if start < len(segment) and segment[start] == "!":
                start += 1
            if start < len(segment) and segment[start] == "]":
                start += 1
            close = segment.find("]", start)
            if close == -1:
                raise PathGlobError(f"unclosed '[' in pattern {text!r}")
            index = close + 1
        else:
            index += 1


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a valid glob pattern, else raise :class:`PathGlobError`."""
    text = _check_text(pattern, "pattern")
    _check_segments(text, "pattern", is_pattern=True)
    return text


def normalize_path(path: object) -> str:
    """Return ``path`` if it is a valid relative POSIX path, else raise :class:`PathGlobError`."""
    text = _check_text(path, "path")
    _check_segments(text, "path", is_pattern=False)
    return text


def parse_rule(rule: object) -> GlobRule:
    """Convert a :class:`GlobRule` or a string (``!`` prefix = negated) into a rule."""
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        if rule.startswith("!"):
            return GlobRule(rule[1:], negated=True)
        return GlobRule(rule)
    raise PathGlobError(f"rule must be a str or GlobRule, not {type(rule).__name__}")


@lru_cache(maxsize=4096)
def _match_segments(patterns: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    if not patterns:
        return not segments
    head, rest = patterns[0], patterns[1:]
    if head == _RECURSIVE:
        if _match_segments(rest, segments):
            return True
        return bool(segments) and _match_segments(patterns, segments[1:])
    if not segments:
        return False
    return fnmatchcase(segments[0], head) and _match_segments(rest, segments[1:])


def match_path(pattern: str, path: str) -> bool:
    """Return True when the whole ``path`` matches the glob ``pattern``."""
    pattern_segments = _check_segments(validate_pattern(pattern), "pattern", is_pattern=True)
    path_segments = _check_segments(normalize_path(path), "path", is_pattern=False)
    return _match_segments(pattern_segments, path_segments)


def _ensure_paths(paths: object) -> list[str]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of str, not a single string")
    return [normalize_path(item) for item in paths]


def _ensure_rules(rules: object) -> list[GlobRule]:
    if isinstance(rules, (str, bytes, GlobRule)) or not isinstance(rules, Sequence):
        raise PathGlobError("rules must be a sequence of str or GlobRule")
    return [parse_rule(rule) for rule in rules]


def filter_paths(paths: Iterable[str], rules: Sequence[GlobRule | str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``rules``.

    A path is selected when the last rule that matches it is positive.  With no
    rules nothing is selected.  Every path and rule is validated first, so a
    malformed entry raises :class:`PathGlobError` even if it would not change
    the result.
    """
    candidates = _ensure_paths(paths)
    parsed = _ensure_rules(rules)
    compiled = [
        (_check_segments(rule.pattern, "pattern", is_pattern=True), rule.negated)
        for rule in parsed
    ]
    selected: set[str] = set()
    for path in candidates:
        segments = tuple(path.split(_SEPARATOR))
        verdict: bool | None = None
        for pattern_segments, negated in compiled:
            if _match_segments(pattern_segments, segments):
                verdict = not negated
        if verdict:
            selected.add(path)
    return tuple(sorted(selected))
