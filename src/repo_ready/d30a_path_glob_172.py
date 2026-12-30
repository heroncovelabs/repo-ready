"""POSIX-style path glob matching with ``**``, negation rules and traversal rejection.

Patterns and paths are relative POSIX paths split on ``/`` and matched one
segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches exactly
  one character and ``[...]`` matches one character from a set (``[!...]`` or
  ``[^...]`` negates it, ``a-z`` is a range, ``]`` first in the set is literal).
  None of them ever cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* As in POSIX, a leading ``.`` in a segment must be matched literally: ``*``,
  ``?`` and ``[...]`` at the start of a segment never match it, and ``**``
  never descends into or matches a segment that starts with ``.``.

A :class:`GlobMatcher` applies an ordered list of :class:`GlobRule` objects in
which a rule written as ``!pattern`` excludes what earlier rules included; the
last rule that matches a path decides whether it is selected.
:meth:`GlobMatcher.filter` returns matches de-duplicated and sorted segment by
segment, so the result is independent of input order.

Absolute paths, empty segments, ``.``/``..`` segments (traversal), control
characters, backslash separators in paths and over-long values are rejected
with :class:`PathGlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

MAX_PATH_LENGTH = 4096
MAX_SEGMENT_LENGTH = 255

_RECURSIVE = "**"
_TRAVERSAL = frozenset({".", ".."})
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# A compiled pattern is one regex per segment, with ``None`` standing for ``**``.
_CompiledPattern = tuple[re.Pattern[str] | None, ...]


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One include (or, when ``negated``, exclude) pattern.

    The pattern is validated at construction time.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile_pattern(self.pattern)

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``"pattern"`` or ``"!pattern"`` into a rule."""
        if not isinstance(text, str):
            raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith("!"):
            return cls(text[1:], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether the pattern matches ``path``, ignoring ``negated``."""
        return glob_match(self.pattern, path)


@dataclass(frozen=True)
class GlobMatcher:
    """An ordered rule list where the last matching rule wins.

    A path no rule matches is not selected, so an empty matcher selects
    nothing.
    """

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        rules = _as_items(self.rules, "rules")
        for rule in rules:
            if not isinstance(rule, GlobRule):
                raise PathGlobError(f"rules must be GlobRule instances, got {type(rule).__name__}")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_patterns(cls, patterns: Iterable[str]) -> GlobMatcher:
        """Build a matcher from strings such as ``["src/**", "!**/*.pyc"]``."""
        return cls(tuple(GlobRule.parse(text) for text in _as_items(patterns, "patterns")))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` is selected by the rules."""
        segments = _split_path(path)
        selected = False
        for rule in self.rules:
            # Only a rule that would flip the current state needs evaluating.
            if selected == rule.negated and _match_segments(_compile_pattern(rule.pattern), segments):
                selected = not rule.negated
        return selected

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected paths, de-duplicated and sorted by :func:`path_sort_key`.

        Every path is validated, even ones that end up not selected.
        """
        unique = {_validate_path(path) for path in _as_items(paths, "paths")}
        return tuple(sorted((path for path in unique if self.matches(path)), key=path_sort_key))


def glob_match(pattern: str, path: str) -> bool:
    """Return whether the glob ``pattern`` matches the whole of ``path``."""
    return _match_segments(_compile_pattern(pattern), _split_path(path))


def match_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the ``paths`` selected by ``patterns`` (``!`` negates), sorted."""
    return GlobMatcher.from_patterns(patterns).filter(paths)


def path_sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment, so ``a/b`` sorts before ``a-b``."""
    return tuple(_split_path(path))


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate ``paths`` and return them de-duplicated in deterministic order."""
    unique = {_validate_path(path) for path in _as_items(paths, "paths")}
    return tuple(sorted(unique, key=path_sort_key))


def _as_items(values: object, kind: str) -> tuple:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{kind} must be an iterable of values, not {type(values).__name__}")
    return tuple(values)


def _split(value: object, kind: str) -> list[str]:
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must be non-empty")
    if len(value) > MAX_PATH_LENGTH:
        raise PathGlobError(f"{kind} is longer than {MAX_PATH_LENGTH} characters")
    if _CONTROL_RE.search(value):
        raise PathGlobError(f"{kind} {value!r} contains control characters")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} {value!r} must be relative")
    segments = value.split("/")
    for segment in segments:
        if not segment:
            raise PathGlobError(f"{kind} {value!r} has an empty segment")
        if segment in _TRAVERSAL:
            raise PathGlobError(f"{kind} {value!r} contains a {segment!r} segment")
        if len(segment) > MAX_SEGMENT_LENGTH:
            raise PathGlobError(f"{kind} {value!r} has a segment longer than {MAX_SEGMENT_LENGTH} characters")
    return segments


def _split_path(path: object) -> list[str]:
    segments = _split(path, "path")
    if any("\\" in segment for segment in segments):
        raise PathGlobError(f"path {path!r} must use '/' separators, not '\\'")
    return segments


def _validate_path(path: object) -> str:
    _split_path(path)
    return path  # type: ignore[return-value]


def _compile_pattern(pattern: object) -> _CompiledPattern:
    if not isinstance(pattern, str):
        raise PathGlobError(f"pattern must be a string, got {type(pattern).__name__}")
    return _compile_segments(pattern)


@lru_cache(maxsize=256)
def _compile_segments(pattern: str) -> _CompiledPattern:
    return tuple(
        None if segment == _RECURSIVE else _translate_segment(segment, pattern)
        for segment in _split(pattern, "pattern")
    )


def _translate_segment(segment: str, pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    literal: list[str] = []
    has_wildcard = False
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            if i + 1 < len(segment) and segment[i + 1] == "*":
                raise PathGlobError(f"pattern {pattern!r}: '**' must be a whole segment")
            parts.append("[^/]*")
            has_wildcard = True
            i += 1
        elif char == "?":
            parts.append("[^/]")
            has_wildcard = True
            i += 1
        elif char == "[":
            char_class, i = _translate_class(segment, i, pattern)
            parts.append(char_class)
            has_wildcard = True
        else:
            char, i = _literal_char(segment, i, pattern)
            parts.append(re.escape(char))
            literal.append(char)
    if not has_wildcard and "".join(literal) in _TRAVERSAL:
        raise PathGlobError(f"pattern {pattern!r} contains an escaped traversal segment")
    regex = "".join(parts)
    if segment[0] in "*?[":
        regex = r"(?!\.)" + regex
    return re.compile(regex)


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` starting at ``start``; return its regex and the next index."""
    i = start + 1
    negate = i < len(segment) and segment[i] in "!^"
    if negate:
        i += 1
    items: list[str] = []
    while True:
        if i >= len(segment):
            raise PathGlobError(f"pattern {pattern!r} has an unclosed '['")
        if segment[i] == "]" and items:
            break
        low, i = _literal_char(segment, i, pattern)
        if i + 1 < len(segment) and segment[i] == "-" and segment[i + 1] != "]":
            high, i = _literal_char(segment, i + 1, pattern)
            if high < low:
                raise PathGlobError(f"pattern {pattern!r} has an invalid range {low!r}-{high!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    body = "".join(items)
    return (f"[^{body}]" if negate else f"[{body}]"), i + 1


def _literal_char(segment: str, i: int, pattern: str) -> tuple[str, int]:
    """Return the character at ``i``, honouring ``\\`` escapes, and the next index."""
    if segment[i] != "\\":
        return segment[i], i + 1
    if i + 1 >= len(segment):
        raise PathGlobError(f"pattern {pattern!r} has a dangling '\\'")
    return segment[i + 1], i + 2


def _match_segments(compiled: _CompiledPattern, segments: list[str]) -> bool:
    # ``states`` holds how many path segments the pattern prefix can consume.
    states = {0}
    for regex in compiled:
        if regex is None:
            expanded: set[int] = set()
            for position in states:
                expanded.add(position)
                while position < len(segments) and not segments[position].startswith("."):
                    position += 1
                    expanded.add(position)
            states = expanded
        else:
            states = {
                position + 1
                for position in states
                if position < len(segments) and regex.fullmatch(segments[position])
            }
        if not states:
            return False
    return len(segments) in states
