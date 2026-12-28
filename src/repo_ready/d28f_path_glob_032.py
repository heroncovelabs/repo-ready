"""POSIX glob matching with ``**``, negation rules and traversal rejection.

Pure standard library.  Paths and patterns are relative POSIX paths matched
one segment at a time: ``*``, ``?`` and ``[...]`` (with ``[!...]`` for
negation) never cross ``/``, and a segment that is exactly ``**`` matches zero
or more whole segments.  Matching is case-sensitive and wildcards match names
starting with ``.`` like any other name.

Paths and patterns are normalized before use: ``.`` segments are dropped,
while empty, absolute, backslash, NUL and ``..`` (traversal) inputs raise
:class:`PathGlobError`.

A rule list is evaluated gitignore-style: a rule starting with ``!`` is a
negation, the last rule that matches a path decides, and a path no rule
matches is not selected.  :func:`filter_paths` returns the selected paths
de-duplicated and sorted segment by segment, so the output never depends on
input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import translate
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"

# A compiled pattern: one regex per segment, ``None`` for a ``**`` segment.
_Compiled = tuple["re.Pattern[str] | None", ...]


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rule lists."""


def _split(text: object, kind: str) -> tuple[str, ...]:
    """Validate ``text`` as a relative POSIX path and return its segments."""
    if not isinstance(text, str):
        raise PathGlobError(f"{kind} must be a string, got {type(text).__name__}")
    if not text:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in text:
        raise PathGlobError(f"{kind} must not contain NUL: {text!r}")
    if "\\" in text:
        raise PathGlobError(f"{kind} must use '/' separators: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {text!r}")
    raw = text.split("/")
    if text.endswith("/"):
        raw.pop()
    segments: list[str] = []
    for segment in raw:
        if segment == "..":
            raise PathGlobError(f"{kind} must not traverse upwards: {text!r}")
        if not segment:
            raise PathGlobError(f"{kind} must not contain empty segments: {text!r}")
        if segment != ".":
            segments.append(segment)
    if not segments:
        raise PathGlobError(f"{kind} must name at least one segment: {text!r}")
    return tuple(segments)


def normalize_path(path: str) -> str:
    """Return ``path`` validated and normalized, e.g. ``./a/b/`` -> ``a/b``."""
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` validated and normalized like :func:`normalize_path`."""
    return "/".join(_split(pattern, "pattern"))


@lru_cache(maxsize=256)
def _compile(pattern: str) -> _Compiled:
    return tuple(
        None if segment == _RECURSIVE else re.compile(translate(segment))
        for segment in pattern.split("/")
    )


def _match_segments(compiled: _Compiled, segments: tuple[str, ...]) -> bool:
    # Track every path index the pattern prefix can end at.
    positions = {0}
    for part in compiled:
        if part is None:
            positions = set(range(min(positions), len(segments) + 1))
        else:
            positions = {
                index + 1
                for index in positions
                if index < len(segments) and part.match(segments[index])
            }
        if not positions:
            return False
    return len(segments) in positions


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    compiled = _compile(normalize_pattern(pattern))
    return _match_segments(compiled, _split(path, "path"))


@dataclass(frozen=True)
class GlobRule:
    """One include rule, or an exclude rule when ``negated`` is true.

    ``pattern`` is normalized at construction time.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "pattern", normalize_pattern(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``text``; a leading ``!`` marks a negation rule."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether this rule's pattern matches ``path``."""
        return match_path(self.pattern, path)

    def __str__(self) -> str:
        return (_NEGATION if self.negated else "") + self.pattern


def parse_rules(texts: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse rule strings in order; see :meth:`GlobRule.parse`."""
    if isinstance(texts, str):
        raise PathGlobError("rules must be an iterable of strings, not a string")
    return tuple(GlobRule.parse(text) for text in texts)


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def filter_paths(paths: Iterable[str], rules: Iterable[GlobRule | str]) -> tuple[str, ...]:
    """Return the normalized ``paths`` selected by ``rules``, sorted.

    Rules may be :class:`GlobRule` objects or rule strings.  The last matching
    rule decides; unmatched paths are dropped.  An empty rule list selects
    nothing.
    """
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a string")
    if isinstance(rules, str):
        raise PathGlobError("rules must be an iterable of rules, not a string")
    parsed = tuple(rule if isinstance(rule, GlobRule) else GlobRule.parse(rule) for rule in rules)
    compiled = [(_compile(rule.pattern), rule.negated) for rule in parsed]
    selected: set[str] = set()
    for path in paths:
        segments = _split(path, "path")
        included = False
        for pattern, negated in compiled:
            if _match_segments(pattern, segments):
                included = not negated
        if included:
            selected.add("/".join(segments))
    return tuple(sorted(selected, key=_sort_key))
