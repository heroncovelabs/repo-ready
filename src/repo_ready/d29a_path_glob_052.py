"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and paths are slash-separated, relative and normalised:

* ``*`` matches any run of characters within one segment, ``?`` exactly one,
  and ``[...]`` a single character class (``[!...]`` negates it).  None of
  them cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* As in POSIX shells, a leading ``.`` in a path segment must be matched by a
  literal ``.`` in the pattern: wildcards and ``**`` skip hidden segments.
* A pattern starting with ``!`` is a negation rule.  Rules are applied in
  order and the last rule that matches a path decides whether it is kept.

Paths and patterns containing empty, ``.`` or ``..`` segments, a leading
``/``, a drive prefix or a NUL character are rejected with
:class:`PathGlobError`, so a pattern can never address anything outside the
tree it is applied to.  Results are returned as unique, code-point sorted
tuples so that output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "PathGlobError",
    "GlobRule",
    "parse_rule",
    "validate_pattern",
    "validate_path",
    "glob_match",
    "select_paths",
]

_SEP = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_WILDCARD_CHARS = frozenset("*?[")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, rules or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A validated pattern plus whether it negates (``!``) earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise PathGlobError(f"rule pattern must be str, not {type(self.pattern).__name__}")
        if type(self.negated) is not bool:
            raise PathGlobError(f"rule negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)


def _check_relative(value: str, kind: str) -> list[str]:
    if type(value) is not str:
        raise PathGlobError(f"{kind} must be str, not {type(value).__name__}")
    if value == "":
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{kind} must not contain NUL: {value!r}")
    if value.startswith(_SEP):
        raise PathGlobError(f"{kind} must be relative, got {value!r}")
    if _DRIVE_RE.match(value):
        raise PathGlobError(f"{kind} must not carry a drive prefix: {value!r}")
    segments = value.split(_SEP)
    for segment in segments:
        if segment in ("", ".", ".."):
            raise PathGlobError(f"{kind} has an invalid segment {segment!r} in {value!r}")
    return segments


def validate_pattern(pattern: str) -> None:
    """Raise :class:`PathGlobError` unless ``pattern`` is a usable glob."""
    segments = _check_relative(pattern, "pattern")
    for segment in segments:
        if segment != _RECURSIVE and "**" in segment:
            raise PathGlobError(f"'**' must be a whole segment in pattern {pattern!r}")
        if "[" in segment and "]" not in segment[segment.index("[") :]:
            raise PathGlobError(f"unclosed '[' in pattern {pattern!r}")


def validate_path(path: str) -> None:
    """Raise :class:`PathGlobError` unless ``path`` is a clean relative path."""
    _check_relative(path, "path")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if type(text) is not str:
        raise PathGlobError(f"rule must be str, not {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION):], negated=True)
    return GlobRule(text, negated=False)


def _segment_match(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        if pattern and pattern[0] in _WILDCARD_CHARS:
            return False
    return fnmatchcase(name, pattern)


@lru_cache(maxsize=4096)
def _match_segments(pats: tuple[str, ...], names: tuple[str, ...]) -> bool:
    if not pats:
        return not names
    head, rest = pats[0], pats[1:]
    if head == _RECURSIVE:
        if _match_segments(rest, names):
            return True
        return bool(names) and not names[0].startswith(".") and _match_segments(pats, names[1:])
    if not names:
        return False
    return _segment_match(head, names[0]) and _match_segments(rest, names[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return whether the whole ``path`` matches ``pattern``."""
    validate_pattern(pattern)
    validate_path(path)
    return _match_segments(tuple(pattern.split(_SEP)), tuple(path.split(_SEP)))


def _coerce_sequence(value: object, kind: str) -> list[object]:
    if not isinstance(value, (list, tuple)):
        raise PathGlobError(f"{kind} must be a list or tuple, not {type(value).__name__}")
    return list(value)


def select_paths(
    rules: Sequence[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted, unique paths kept by ``rules``.

    ``rules`` is a sequence of strings (parsed with :func:`parse_rule`) or
    :class:`GlobRule` objects.  A path is kept when the last rule matching it
    is a positive rule; a path matched by no rule is dropped.  An empty rule
    list keeps nothing.
    """
    parsed: list[GlobRule] = []
    for item in _coerce_sequence(rules, "rules"):
        if isinstance(item, GlobRule):
            parsed.append(item)
        elif type(item) is str:
            parsed.append(parse_rule(item))
        else:
            raise PathGlobError(f"rule must be str or GlobRule, not {type(item).__name__}")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError(f"paths must be an iterable of str, not {type(paths).__name__}")
    kept: set[str] = set()
    seen: set[str] = set()
    for path in paths:
        if type(path) is not str:
            raise PathGlobError(f"path must be str, not {type(path).__name__}")
        validate_path(path)
        if path in seen:
            continue
        seen.add(path)
        included = False
        segments = tuple(path.split(_SEP))
        for rule in parsed:
            if _match_segments(tuple(rule.pattern.split(_SEP)), segments):
                included = not rule.negated
        if included:
            kept.add(path)
    return tuple(sorted(kept))
