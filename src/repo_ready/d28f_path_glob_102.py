"""POSIX-style glob matching for repository-relative paths (variant d28f-102).

Patterns are matched one ``/``-separated segment at a time: ``*``, ``?`` and
``[...]`` (with ``[!...]`` negation) never cross ``/``, and a segment that is
exactly ``**`` matches zero or more whole segments.  As in POSIX ``glob``, a
leading ``.`` in a path segment is only matched by a pattern segment that
also starts with a literal ``.``; ``**`` never descends into such segments.

A rule list is evaluated in order and the last matching rule wins: a plain
pattern includes a path, a pattern prefixed with ``!`` excludes it again.
Paths that no rule matches are excluded.  :func:`filter_paths` returns the
included paths de-duplicated and sorted segment by segment, so the result is
independent of input order.

Paths and patterns must be relative POSIX paths; absolute paths, backslashes,
NUL bytes and ``..`` traversal segments raise :class:`GlobError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TypeVar

_T = TypeVar("_T")
_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A single compiled glob rule.

    ``pattern`` is the normalized pattern without the ``!`` prefix and
    ``negated`` tells whether a match excludes rather than includes a path.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "pattern", _normalize_pattern(self.pattern))

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.pattern.split("/"))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return _match_segments(self.segments, tuple(normalize_path(path).split("/")))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise GlobError(f"pattern must be a string, got {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def compile_rules(patterns: Iterable[str]) -> tuple[GlobRule, ...]:
    """Parse every pattern in ``patterns``, preserving order."""
    return tuple(parse_rule(text) for text in _as_tuple(patterns, "patterns"))


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized relative POSIX path.

    ``.`` and empty segments are dropped.  Raises :class:`GlobError` for
    non-strings, empty paths, absolute paths, backslashes, NUL bytes and
    ``..`` segments.
    """
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    _check_characters(path, "path")
    if path.startswith("/"):
        raise GlobError(f"path must be relative: {path!r}")
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise GlobError(f"path must not contain '..' segments: {path!r}")
    if not parts:
        raise GlobError(f"path must name a file: {path!r}")
    return "/".join(parts)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern``.

    ``pattern`` must not be negated; use :func:`is_included` for rule lists.
    """
    rule = parse_rule(pattern)
    if rule.negated:
        raise GlobError(f"match_path does not accept negated patterns: {pattern!r}")
    return rule.matches(path)


def is_included(rules: Iterable[GlobRule | str], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a non-negated one."""
    parts = tuple(normalize_path(path).split("/"))
    included = False
    for rule in _as_rules(rules):
        if _match_segments(rule.segments, parts):
            included = not rule.negated
    return included


def filter_paths(rules: Iterable[GlobRule | str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the normalized ``paths`` included by ``rules``, de-duplicated and sorted."""
    compiled = _as_rules(rules)
    normalized = {normalize_path(path) for path in _as_tuple(paths, "paths")}
    return tuple(
        sorted(
            (path for path in normalized if is_included(compiled, path)),
            key=_sort_key,
        )
    )


def _sort_key(path: str) -> tuple[str, ...]:
    # Comparing segment tuples keeps "a/b" before "a-b" regardless of "/" ordering.
    return tuple(path.split("/"))


def _as_tuple(values: Iterable[_T], label: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{label} must be an iterable, not a single string")
    try:
        return tuple(values)
    except TypeError:
        raise GlobError(f"{label} must be an iterable") from None


def _as_rules(rules: Iterable[GlobRule | str]) -> tuple[GlobRule, ...]:
    return tuple(
        rule if isinstance(rule, GlobRule) else parse_rule(rule)
        for rule in _as_tuple(rules, "rules")
    )


def _check_characters(text: str, label: str) -> None:
    if not text:
        raise GlobError(f"{label} must be a non-empty string")
    if "\x00" in text:
        raise GlobError(f"{label} must not contain NUL bytes")
    if "\\" in text:
        raise GlobError(f"{label} must use '/' separators: {text!r}")


def _normalize_pattern(pattern: str) -> str:
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    _check_characters(pattern, "pattern")
    if pattern.startswith("/"):
        raise GlobError(f"pattern must be relative: {pattern!r}")
    parts = pattern.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise GlobError(f"pattern has an empty, '.' or '..' segment: {pattern!r}")
        if _RECURSIVE in part and part != _RECURSIVE:
            raise GlobError(f"'**' must be a whole segment: {pattern!r}")
    return pattern


def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatchcase(name, pattern)


def _match_segments(pattern: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    """Run ``parts`` through the pattern as an NFA over segment indices."""

    def advance_recursive(states: set[int]) -> set[int]:
        # "**" may match zero segments, so it can be skipped freely.
        pending = list(states)
        while pending:
            index = pending.pop()
            if index < len(pattern) and pattern[index] == _RECURSIVE and index + 1 not in states:
                states.add(index + 1)
                pending.append(index + 1)
        return states

    states = advance_recursive({0})
    for part in parts:
        following: set[int] = set()
        for index in states:
            if index == len(pattern):
                continue
            segment = pattern[index]
            if segment == _RECURSIVE:
                if not part.startswith("."):
                    following.add(index)
            elif _segment_matches(segment, part):
                following.add(index + 1)
        if not following:
            return False
        states = advance_recursive(following)
    return len(pattern) in states
