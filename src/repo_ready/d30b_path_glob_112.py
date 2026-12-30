"""POSIX-style path globbing with ``**``, negation and traversal rejection.

Patterns and paths are repository-relative, ``/``-separated strings.  Both are
validated strictly: absolute paths, empty segments, ``.`` and ``..`` segments,
trailing slashes and NUL characters raise :class:`PathGlobError`.

Matching works one segment at a time:

* ``*``, ``?`` and ``[...]`` never cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* As in POSIX shells, a wildcard never matches a leading ``.`` in a name; a
  segment must start with ``.`` in the pattern to match a dot-file.
* ``**`` therefore never descends into dot-directories unless the pattern
  names them literally.

Negation follows gitignore-style rules: a pattern prefixed with ``!`` removes
paths matched by the earlier rules, and the last matching rule decides.  A path
is selected by :func:`path_glob` when its final decision is "include".

:func:`path_glob` returns the selected paths as a sorted tuple without
duplicates, so the output does not depend on input order.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "path_glob",
]

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _split_relative(text: str, what: str) -> tuple[str, ...]:
    """Validate a relative ``/``-separated string and split it into segments."""
    if text == "":
        raise PathGlobError(f"{what} must not be empty")
    if "\x00" in text:
        raise PathGlobError(f"{what} must not contain NUL characters: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{what} must be relative, not absolute: {text!r}")
    segments = tuple(text.split("/"))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment (double or trailing slash): {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain '{segment}' segments: {text!r}")
    return segments


def _validate_pattern(pattern: object) -> tuple[str, ...]:
    text = _check_text(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not carry a '!' prefix here; use parse_rule: {text!r}")
    return _split_relative(text, "pattern")


def _validate_path(path: object) -> tuple[str, ...]:
    text = _check_text(path, "path")
    return _split_relative(text, "path")


def _segment_matches(pattern_segment: str, name: str) -> bool:
    if name.startswith(".") and not pattern_segment.startswith("."):
        return False
    return fnmatchcase(name, pattern_segment)


def _descend(starts: set[int], names: tuple[str, ...]) -> set[int]:
    """Positions reachable from ``starts`` by consuming one or more segments."""
    reached: set[int] = set()
    frontier = {position + 1 for position in starts if position < len(names) and not names[position].startswith(".")}
    while frontier:
        reached |= frontier
        frontier = {
            position + 1
            for position in frontier
            if position < len(names) and not names[position].startswith(".")
        } - reached
    return reached


def _match_segments(pattern: tuple[str, ...], names: tuple[str, ...]) -> bool:
    """Return whether the segmented pattern matches the segmented path.

    Tracks the set of path positions reachable after each pattern segment, so
    the cost is bounded by ``len(pattern) * len(names)`` and deep paths cannot
    exhaust the recursion limit.
    """
    count = len(names)
    reachable = {0}
    last = len(pattern) - 1
    for index, segment in enumerate(pattern):
        if segment == _RECURSIVE and index == last and index > 0:
            # A trailing ``**`` means "everything below", so it needs one segment.
            reachable = _descend(reachable, names)
        elif segment == _RECURSIVE:
            expanded: set[int] = set()
            active = False
            for position in range(count + 1):
                if position in reachable:
                    active = True
                if active:
                    expanded.add(position)
                if position < count and names[position].startswith("."):
                    active = False
            reachable = expanded
        else:
            reachable = {
                position + 1
                for position in reachable
                if position < count and _segment_matches(segment, names[position])
            }
        if not reachable:
            return False
    return count in reachable


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern with a negation flag.

    ``pattern`` is the pattern without any ``!`` prefix.  ``negated`` must be a
    real ``bool``; ``GlobRule("x", 1)`` raises :class:`TypeError`.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _validate_pattern(self.pattern)
        if type(self.negated) is not bool:
            raise TypeError(f"negated must be a bool, not {type(self.negated).__name__}")


def parse_rule(text: object) -> GlobRule:
    """Parse ``"!pattern"`` or ``"pattern"`` into a :class:`GlobRule`."""
    text = _check_text(text, "rule")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobRule(body, negated)


def match_path(pattern: object, path: object) -> bool:
    """Return whether ``path`` matches ``pattern`` (no negation handling)."""
    pattern_segments = _validate_pattern(pattern)
    path_segments = _validate_path(path)
    return _match_segments(pattern_segments, path_segments)


def _as_rule(item: object) -> GlobRule:
    if isinstance(item, GlobRule):
        return item
    if type(item) is str:
        return parse_rule(item)
    raise TypeError(f"rule must be a str or GlobRule, not {type(item).__name__}")


def path_glob(rules: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    ``rules`` is a list or tuple of ``str`` (``"!"`` prefix negates) or
    :class:`GlobRule` values, applied in order; the last matching rule decides.
    An empty ``rules`` selects nothing.  ``paths`` is a list or tuple of
    relative path strings; every path is validated even when no rule could
    select it.
    """
    if type(rules) not in (list, tuple):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    if type(paths) not in (list, tuple):
        raise TypeError(f"paths must be a list or tuple, not {type(paths).__name__}")

    compiled: list[tuple[tuple[str, ...], bool]] = []
    for item in rules:
        rule = _as_rule(item)
        compiled.append((_validate_pattern(rule.pattern), rule.negated))

    selected: set[str] = set()
    for raw in paths:
        path = _check_text(raw, "path")
        names = _validate_path(path)
        included = False
        for pattern_segments, negated in compiled:
            if _match_segments(pattern_segments, names):
                included = not negated
        if included:
            selected.add(path)
    return tuple(sorted(selected))
