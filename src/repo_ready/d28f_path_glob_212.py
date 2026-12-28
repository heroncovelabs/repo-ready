"""POSIX path glob matching with ``**``, negation rules and traversal rejection.

Paths and patterns are relative POSIX strings compared one ``/``-separated
segment at a time:

* ``*`` matches any run of characters, ``?`` exactly one and ``[...]`` a
  character class (``[!...]`` negates it); none of them crosses ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* As in POSIX ``glob``, a name starting with ``.`` is only matched by a
  pattern segment that itself starts with a literal ``.``; wildcards and
  ``**`` never match hidden names.

:func:`select_paths` evaluates rules in order and the last matching rule
wins; a rule written with a leading ``!`` excludes what earlier rules
included, and a path no rule matches is excluded.  The selection is
de-duplicated and sorted segment by segment, so the output is independent of
input order.

Absolute paths, empty segments, ``.`` and ``..`` segments, backslashes and NUL
characters are rejected with :class:`PathGlobError` in both paths and
patterns, so neither can reach outside the root they are relative to.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rule lists."""


def _split(value: object, kind: str) -> tuple[str, ...]:
    """Validate a relative POSIX path or pattern and return its segments."""
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in value or "\\" in value:
        raise PathGlobError(f"{kind} {value!r} must not contain NUL or backslash characters")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} {value!r} must be relative, not absolute")
    segments = tuple(value.split("/"))
    if "" in segments:
        raise PathGlobError(f"{kind} {value!r} contains an empty segment")
    if _TRAVERSAL_SEGMENTS.intersection(segments):
        raise PathGlobError(f"{kind} {value!r} contains a '.' or '..' segment")
    return segments


def _iter_items(values: object, kind: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{kind} must be an iterable of strings, got {type(values).__name__}")
    return values


def _match_segment(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


def _match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match_from(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            if match_from(i + 1, j):
                return True
            return j < len(path) and not path[j].startswith(".") and match_from(i, j + 1)
        return j < len(path) and _match_segment(pattern[i], path[j]) and match_from(i + 1, j + 1)

    return match_from(0, 0)


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern, optionally negated.

    ``pattern`` is validated at construction time; invalid values raise
    :class:`PathGlobError`.  Use :meth:`parse` to build a rule from its
    textual ``!pattern`` form.
    """

    pattern: str
    negate: bool = False
    segments: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negate, bool):
            raise PathGlobError(f"negate must be a bool, got {type(self.negate).__name__}")
        object.__setattr__(self, "segments", _split(self.pattern, "pattern"))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``pattern`` or ``!pattern`` (negated)."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negate=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return _match(self.segments, _split(path, "path"))

    def __str__(self) -> str:
        return f"{_NEGATION}{self.pattern}" if self.negate else self.pattern


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def compile_rules(patterns: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse ``patterns`` in order; :class:`GlobRule` items are kept as is."""
    return tuple(
        item if isinstance(item, GlobRule) else GlobRule.parse(item) for item in _iter_items(patterns, "patterns")
    )


def select_paths(paths: Iterable[str], patterns: Iterable[str | GlobRule]) -> tuple[str, ...]:
    """Return the unique ``paths`` selected by ``patterns``, sorted by segment.

    Every path is validated, even if no rule could select it.  The last rule
    matching a path decides: it is selected unless that rule is negated.
    """
    rules = compile_rules(patterns)
    candidates: dict[str, tuple[str, ...]] = {}
    for path in _iter_items(paths, "paths"):
        candidates[path] = _split(path, "path")
    selected = []
    for path, segments in candidates.items():
        decision = False
        for rule in rules:
            if _match(rule.segments, segments):
                decision = not rule.negate
        if decision:
            selected.append(path)
    return tuple(sorted(selected, key=candidates.__getitem__))
