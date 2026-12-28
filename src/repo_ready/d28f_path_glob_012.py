"""Stdlib-only POSIX path globbing with ``**``, negation and traversal checks.

Patterns and paths are relative, ``/``-separated strings.  Within a segment
``*``, ``?`` and ``[...]`` never match ``/``; a segment that is exactly ``**``
matches zero or more whole segments.  A pattern prefixed with ``!`` is a
negation rule.  Rules are applied in order and the last rule that matches a
path decides whether it is kept (gitignore style), so a path is returned only
when its final matching rule is a positive one.

Paths containing ``..``, ``.``, empty segments, a leading ``/`` or NUL are
rejected rather than matched, so callers cannot be tricked into escaping the
tree they are globbing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "MAX_LENGTH",
    "GlobRule",
    "PathGlobError",
    "filter_paths",
    "match_path",
    "parse_rule",
    "validate_path",
    "validate_pattern",
]

MAX_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

_NEGATION = "!"
_RECURSIVE = "**"
_SEPARATOR = "/"


class PathGlobError(ValueError):
    """Raised when a pattern, path or rule is malformed."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{name} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{name} exceeds {MAX_LENGTH} characters")
    if "\0" in value:
        raise PathGlobError(f"{name} must not contain NUL")
    return value


def _check_segments(value: str, name: str) -> tuple[str, ...]:
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{name} must be relative: {value!r}")
    segments = tuple(value.split(_SEPARATOR))
    for segment in segments:
        if segment in ("", ".", ".."):
            raise PathGlobError(f"{name} has invalid segment {segment!r}: {value!r}")
    return segments


def validate_path(path: object) -> tuple[str, ...]:
    """Return the segments of a concrete relative path, rejecting traversal."""
    text = _check_str(path, "path")
    return _check_segments(text, "path")


def validate_pattern(pattern: object) -> tuple[str, ...]:
    """Return the segments of a glob pattern (without any ``!`` prefix)."""
    text = _check_str(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise PathGlobError("pattern must not start with '!'; use parse_rule for negation")
    return _check_segments(text, "pattern")


@dataclass(frozen=True)
class GlobRule:
    """A glob ``pattern`` plus whether a match excludes (``negated``) the path."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True if this rule's pattern matches ``path``."""
        return match_path(self.pattern, path)


def parse_rule(text: object) -> GlobRule:
    """Parse ``"!pattern"`` or ``"pattern"`` into a :class:`GlobRule`."""
    value = _check_str(text, "rule")
    if value.startswith(_NEGATION):
        return GlobRule(value[1:], negated=True)
    return GlobRule(value, negated=False)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        # Zero segments, or consume one path segment and retry.
        if _match_segments(rest, path):
            return True
        return bool(path) and _match_segments(pattern, path[1:])
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def match_path(pattern: object, path: object) -> bool:
    """Return True if the glob ``pattern`` matches the relative ``path``."""
    pattern_segments = validate_pattern(pattern)
    path_segments = validate_path(path)
    return _match_segments(pattern_segments, path_segments)


def _as_rules(rules: Sequence[GlobRule | str]) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise TypeError("rules must be a sequence of GlobRule or str")
    parsed: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_rule(item))
        else:
            raise TypeError(f"rule must be GlobRule or str, not {type(item).__name__}")
    return tuple(parsed)


def filter_paths(rules: Sequence[GlobRule | str], paths: Iterable[str]) -> list[str]:
    """Return the kept paths in deterministic (code point) sorted order.

    Each path is kept when the last rule matching it is positive.  Duplicate
    input paths are reported once.  Invalid paths raise :class:`PathGlobError`
    even when no rule would match them.
    """
    parsed = _as_rules(rules)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str")
    kept: set[str] = set()
    for path in paths:
        validate_path(path)
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            kept.add(path)
    return sorted(kept)
