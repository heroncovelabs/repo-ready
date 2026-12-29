"""Stdlib-only POSIX path glob matching with ``**``, negation and sorting.

Paths and patterns are relative, ``/``-separated strings.  A pattern is split
into segments; ``*``, ``?`` and ``[...]`` match within one segment only, and a
segment that is exactly ``**`` matches zero or more whole segments.  Backslash
escapes are not supported, so backslashes are rejected.

A rule list is evaluated gitignore-style: the last rule that matches a path
decides it.  A rule prefixed with ``!`` is negated, so a path is selected when
its last matching rule is positive and it is not selected when no rule matches.

Invalid input raises :class:`PathGlobError` (a ``ValueError``) for malformed
values and ``TypeError`` for values of the wrong type.  Absolute paths, empty
segments, ``.``/``..`` segments, NUL characters and backslashes are rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "filter_paths",
    "match_path",
    "parse_rule",
    "validate_path",
    "validate_pattern",
]

RECURSIVE_SEGMENT = "**"
NEGATION_PREFIX = "!"
_FORBIDDEN_CHARS = frozenset({"\x00", "\\"})


class PathGlobError(ValueError):
    """Raised when a path, pattern or rule is malformed."""


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_common(text: str, what: str) -> None:
    if text == "":
        raise PathGlobError(f"{what} must not be empty")
    if any(ch in _FORBIDDEN_CHARS for ch in text):
        raise PathGlobError(f"{what} contains a NUL character or backslash: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{what} must be relative, got {text!r}")
    if text.endswith("/"):
        raise PathGlobError(f"{what} must not end with '/': {text!r}")


def _split_segments(text: str, what: str) -> tuple[str, ...]:
    segments = tuple(text.split("/"))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain '.' or '..' segments: {text!r}")
    return segments


def _check_brackets(segment: str, text: str) -> None:
    index = 0
    while index < len(segment):
        if segment[index] == "[":
            body = index + 1
            if body < len(segment) and segment[body] == "!":
                body += 1
            if body < len(segment) and segment[body] == "]":
                body += 1  # a leading ']' is a literal member of the set
            close = segment.find("]", body)
            if close == -1:
                raise PathGlobError(f"unclosed '[' in pattern {text!r}")
            index = close
        index += 1


def validate_path(path: object) -> str:
    """Return ``path`` if it is a valid relative path, else raise."""
    text = _require_str(path, "path")
    _check_common(text, "path")
    _split_segments(text, "path")
    return text


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a valid glob pattern, else raise."""
    text = _require_str(pattern, "pattern")
    _check_common(text, "pattern")
    for segment in _split_segments(text, "pattern"):
        if segment != RECURSIVE_SEGMENT:
            _check_brackets(segment, text)
    return text


@dataclass(frozen=True)
class GlobRule:
    """A single glob pattern, optionally negated."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    raw = _require_str(text, "rule")
    negated = raw.startswith(NEGATION_PREFIX)
    pattern = raw[1:] if negated else raw
    if pattern == "":
        raise PathGlobError("rule has no pattern after '!'" if negated else "rule must not be empty")
    return GlobRule(validate_pattern(pattern), negated)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == RECURSIVE_SEGMENT:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def match_path(pattern: object, path: object) -> bool:
    """Return True when the glob ``pattern`` matches the whole ``path``."""
    pattern_text = validate_pattern(pattern)
    path_text = validate_path(path)
    return _match_segments(tuple(pattern_text.split("/")), tuple(path_text.split("/")))


def _coerce_rules(rules: object) -> tuple[GlobRule, ...]:
    if not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    result: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_rule(item))
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(item).__name__}")
    return tuple(result)


def _selected(path: str, rules: Sequence[GlobRule]) -> bool:
    decision = False
    for rule in rules:
        if match_path(rule.pattern, path):
            decision = not rule.negated
    return decision


def filter_paths(paths: object, rules: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    ``paths`` is a list or tuple of relative path strings.  ``rules`` is a list
    or tuple of pattern strings (``"!"`` prefix negates) or :class:`GlobRule`
    objects.  Every path and rule is validated before any matching happens.
    """
    if not isinstance(paths, (list, tuple)):
        raise TypeError(f"paths must be a list or tuple, not {type(paths).__name__}")
    validated = [validate_path(p) for p in paths]
    compiled = _coerce_rules(rules)
    selected = {p for p in validated if _selected(p, compiled)}
    return tuple(sorted(selected))
