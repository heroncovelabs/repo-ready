"""POSIX-style glob matching for repository-relative paths (variant d28f-162).

Patterns are matched one ``/``-separated segment at a time: ``*``, ``?`` and
bracket expressions (``[abc]``, ``[a-z]``, ``[!abc]``) never cross ``/``, and
a segment that is exactly ``**`` matches zero or more whole segments.
Matching is case-sensitive and leading dots are not special.

A :class:`GlobRule` prefixed with ``!`` is a negation.  :func:`filter_paths`
applies rules in order and the last rule that matches a path decides whether
it is selected, as in ``.gitignore``.  Paths and patterns that are absolute or
contain ``..`` are rejected with :class:`GlobError`, and results are always
de-duplicated and sorted segment by segment so they never depend on input
order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A normalized glob pattern, optionally negated.

    Invalid patterns raise :class:`GlobError` at construction time.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "pattern", normalize_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether the pattern (ignoring negation) matches ``path``."""
        return match_path(self.pattern, path)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.startswith(_NEGATION):
        return GlobRule(stripped[1:], negated=True)
    return GlobRule(stripped)


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Empty and ``.`` segments are dropped.  Raises :class:`GlobError` for
    non-strings, empty paths, backslashes, NUL bytes, absolute paths and
    ``..`` segments.
    """
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized like :func:`normalize_path`.

    Additionally rejects ``**`` mixed with other characters in one segment
    and unterminated bracket expressions.
    """
    segments = _split(pattern, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
        if not _brackets_closed(segment):
            raise GlobError(f"unterminated bracket expression: {pattern!r}")
    return "/".join(segments)


def match_path(pattern: str, path: str) -> bool:
    """Return whether glob ``pattern`` matches the whole of ``path``."""
    return _match(
        tuple(normalize_pattern(pattern).split("/")),
        tuple(normalize_path(path).split("/")),
    )


def filter_paths(
    paths: Iterable[str], rules: Iterable[str | GlobRule]
) -> tuple[str, ...]:
    """Return the normalized paths selected by ``rules``, sorted and unique.

    String rules are parsed with :func:`parse_rule`.  A path is selected when
    the last rule matching it is not negated; with no rules nothing is
    selected.
    """
    compiled = _compile_rules(rules)
    selected = {
        path for path in _normalize_paths(paths) if _is_selected(path, compiled)
    }
    return sort_paths(selected)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Return unique normalized ``paths`` sorted segment by segment.

    Comparing segments keeps ``a/b`` before ``a-b`` and ``a.txt``, so
    siblings in a directory stay grouped after their parent.
    """
    unique = set(_normalize_paths(paths))
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def _normalize_paths(paths: Iterable[str]) -> list[str]:
    if isinstance(paths, str):
        raise GlobError("paths must be an iterable of strings, not a string")
    try:
        items = list(paths)
    except TypeError:
        raise GlobError("paths must be an iterable of strings") from None
    return [normalize_path(path) for path in items]


def _compile_rules(rules: Iterable[str | GlobRule]) -> list[GlobRule]:
    if isinstance(rules, str):
        raise GlobError("rules must be an iterable of rules, not a string")
    try:
        items = list(rules)
    except TypeError:
        raise GlobError("rules must be an iterable of rules") from None
    return [rule if isinstance(rule, GlobRule) else parse_rule(rule) for rule in items]


def _is_selected(path: str, rules: list[GlobRule]) -> bool:
    for rule in reversed(rules):
        if rule.matches(path):
            return not rule.negated
    return False


def _split(value: str, label: str) -> list[str]:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise GlobError(f"{label} must not contain NUL bytes")
    if "\\" in value:
        raise GlobError(f"{label} must use '/' separators: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{label} must be repository-relative: {value!r}")
    segments = [segment for segment in value.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise GlobError(f"{label} must not traverse outside the root: {value!r}")
    if not segments:
        raise GlobError(f"{label} must be non-empty: {value!r}")
    return segments


def _brackets_closed(segment: str) -> bool:
    index = 0
    while index < len(segment):
        if segment[index] != "[":
            index += 1
            continue
        end = index + 1
        if end < len(segment) and segment[end] == "!":
            end += 1
        if end < len(segment) and segment[end] == "]":
            end += 1  # a leading "]" is a literal member of the set
        end = segment.find("]", end)
        if end == -1:
            return False
        index = end + 1
    return True


@lru_cache(maxsize=4096)
def _match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        # "**" matches zero segments, or consumes one and stays in place.
        return _match(rest, path) or (bool(path) and _match(pattern, path[1:]))
    return bool(path) and fnmatchcase(path[0], head) and _match(rest, path[1:])
