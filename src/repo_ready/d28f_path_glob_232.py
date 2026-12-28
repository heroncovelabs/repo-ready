"""POSIX path glob matching with ``**``, negation rules and traversal rejection.

Patterns and paths are relative POSIX paths compared one ``/`` segment at a
time.  Within a segment ``*``, ``?`` and ``[...]`` behave as in
:func:`fnmatch.fnmatchcase` and never cross ``/``; a segment that is exactly
``**`` matches zero or more whole segments.  Matching is case-sensitive.

A rule prefixed with ``!`` is a negation.  :func:`select_paths` applies rules
in order and the last rule that matches a path decides whether it is
selected, as in ``.gitignore``.  Results are de-duplicated and sorted by
their segments so output never depends on input order.

Absolute paths, backslashes, NUL bytes and ``..`` segments are rejected with
:class:`PathGlobError`; ``.`` segments and repeated or trailing slashes are
dropped.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


def _split(value: object, kind: str) -> tuple[str, ...]:
    """Validate ``value`` as a relative POSIX path and return its segments."""
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{kind} must not contain NUL bytes: {value!r}")
    if "\\" in value:
        raise PathGlobError(f"{kind} must use '/' separators: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    parts = tuple(part for part in value.split("/") if part not in ("", "."))
    if ".." in parts:
        raise PathGlobError(f"{kind} must not traverse upwards: {value!r}")
    if not parts:
        raise PathGlobError(f"{kind} must name at least one segment: {value!r}")
    return parts


def normalize_path(path: str) -> str:
    """Return ``path`` as a canonical relative POSIX path.

    >>> normalize_path("./src//pkg/a.py")
    'src/pkg/a.py'
    """
    return "/".join(_split(path, "path"))


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


@dataclass(frozen=True)
class GlobRule:
    """One compiled glob rule; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        segments = _split(self.pattern, "pattern")
        for segment in segments:
            if _RECURSIVE in segment and segment != _RECURSIVE:
                raise PathGlobError(
                    f"'**' must be a whole path segment: {self.pattern!r}"
                )
        object.__setattr__(self, "pattern", "/".join(segments))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``; a leading ``!`` marks a negation."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.pattern.split("/"))

    def matches(self, path: str) -> bool:
        """Return whether normalized ``path`` matches this rule's pattern."""
        return _match_segments(self.segments, _split(path, "path"))

    def __str__(self) -> str:
        return (_NEGATION if self.negated else "") + self.pattern


@lru_cache(maxsize=1024)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match_from(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            return match_from(i + 1, j) or (j < len(path) and match_from(i, j + 1))
        return (
            j < len(path)
            and fnmatchcase(path[j], pattern[i])
            and match_from(i + 1, j + 1)
        )

    return match_from(0, 0)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def parse_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse rule strings (``!`` for negation) and pass through ``GlobRule``s."""
    if isinstance(rules, str):
        raise PathGlobError("rules must be an iterable of strings, not a string")
    try:
        items = tuple(rules)
    except TypeError:
        raise PathGlobError("rules must be an iterable of strings") from None
    return tuple(
        rule if isinstance(rule, GlobRule) else GlobRule.parse(rule) for rule in items
    )


def select_paths(
    paths: Iterable[str], rules: Iterable[str | GlobRule]
) -> tuple[str, ...]:
    """Return the normalized paths selected by ``rules``, sorted by segment.

    A path is selected when the last rule matching it is not negated; paths
    that match no rule are not selected.
    """
    compiled = parse_rules(rules)
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a string")
    try:
        items = tuple(paths)
    except TypeError:
        raise PathGlobError("paths must be an iterable of strings") from None
    selected: set[str] = set()
    for path in {normalize_path(item) for item in items}:
        segments = _split(path, "path")
        verdict = False
        for rule in compiled:
            if _match_segments(rule.segments, segments):
                verdict = not rule.negated
        if verdict:
            selected.add(path)
    return tuple(sorted(selected, key=_sort_key))
