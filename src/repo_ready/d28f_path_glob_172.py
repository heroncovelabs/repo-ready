"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and paths are plain repository-relative POSIX strings separated by
``/``.  Both are split into segments before matching:

* ``*``, ``?`` and ``[...]`` match within one segment and never cross ``/``.
  ``*`` and ``?`` match a leading dot like any other character.
* A segment that is exactly ``**`` matches zero or more path segments.
* ``**`` used anywhere else inside a segment is rejected.

:func:`path_glob` applies an ordered list of rules gitignore-style: a rule
prefixed with ``!`` is a negation, and for each path the last rule that
matches decides whether it is selected.  The result is a sorted, de-duplicated
list of selected paths.

Invalid input raises :class:`PathGlobError` (a ``ValueError``), or
``TypeError`` when a value has the wrong Python type.  Absolute paths, empty
segments, ``.``/``..`` segments, backslashes and control characters are always
rejected, so no pattern or path can name something outside the repository.

The module uses only the standard library.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Union

__all__ = [
    "GlobRule",
    "PathGlobError",
    "compile_rule",
    "match_glob",
    "path_glob",
    "validate_path",
    "validate_pattern",
]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\\")


class PathGlobError(ValueError):
    """Raised when a pattern, rule or path is malformed or unsafe."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches.

    ``pattern`` never carries the ``!`` prefix; ``negated`` records it.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True if this rule's pattern matches ``path`` (ignoring negation)."""
        return match_glob(self.pattern, path)


RuleLike = Union[str, GlobRule]


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{name} must not be empty")
    for ch in value:
        if ch in _FORBIDDEN_CHARS:
            raise PathGlobError(f"{name} must not contain backslashes: {value!r}")
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathGlobError(f"{name} must not contain control characters: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{name} must be relative, not absolute: {value!r}")
    if value.endswith(_SEPARATOR):
        raise PathGlobError(f"{name} must not end with '/': {value!r}")
    return value


def _check_segments(value: str, name: str, allow_recursive: bool) -> list[str]:
    segments = value.split(_SEPARATOR)
    for seg in segments:
        if seg == "":
            raise PathGlobError(f"{name} contains an empty segment: {value!r}")
        if seg == "..":
            raise PathGlobError(f"{name} must not traverse upwards with '..': {value!r}")
        if seg == ".":
            raise PathGlobError(f"{name} must not contain '.' segments: {value!r}")
        if seg == _RECURSIVE and not allow_recursive:
            raise PathGlobError(f"{name} must not use '**' here: {value!r}")
        if _RECURSIVE in seg and seg != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole segment: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Check that ``path`` is a concrete relative POSIX path and return it.

    Raises ``TypeError`` for non-``str`` values and :class:`PathGlobError`
    for empty, absolute, traversing or otherwise malformed paths.  Wildcards
    are not allowed in a path.
    """
    text = _check_text(path, "path")
    _check_segments(text, "path", allow_recursive=False)
    if any(ch in text for ch in "*?[]"):
        raise PathGlobError(f"path must not contain glob characters: {text!r}")
    return text


def validate_pattern(pattern: object) -> str:
    """Check that ``pattern`` is a well-formed glob (without ``!``) and return it."""
    text = _check_text(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not start with '!'; use a negated rule: {text!r}")
    _check_segments(text, "pattern", allow_recursive=True)
    return text


def compile_rule(rule: RuleLike) -> GlobRule:
    """Turn ``"pat"``, ``"!pat"`` or a :class:`GlobRule` into a validated :class:`GlobRule`."""
    if isinstance(rule, GlobRule):
        return rule
    if not isinstance(rule, str):
        raise TypeError(f"rule must be str or GlobRule, not {type(rule).__name__}")
    if rule.startswith(_NEGATION):
        return GlobRule(validate_pattern(rule[len(_NEGATION):]), negated=True)
    return GlobRule(validate_pattern(rule), negated=False)


@lru_cache(maxsize=1024)
def _segment_regex(segment: str) -> re.Pattern[str]:
    # Build the regex from fnmatch's translation so that *, ? and [...] have
    # the usual meaning; each segment is matched on its own, so '/' never
    # appears in the input.
    return re.compile(fnmatch.translate(segment))


def _match_segments(pats: tuple[str, ...], names: tuple[str, ...]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def go(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(pats):
            result = j == len(names)
        elif pats[i] == _RECURSIVE:
            # zero segments, or let '**' swallow one more name
            result = go(i + 1, j) or (j < len(names) and go(i, j + 1))
        else:
            result = (
                j < len(names)
                and _segment_regex(pats[i]).fullmatch(names[j]) is not None
                and go(i + 1, j + 1)
            )
        memo[key] = result
        return result

    return go(0, 0)


def match_glob(pattern: str, path: str) -> bool:
    """Return True if the glob ``pattern`` matches the concrete relative ``path``.

    ``pattern`` must not carry a ``!`` prefix; negation is handled by
    :func:`path_glob`.
    """
    pat = validate_pattern(pattern)
    name = validate_path(path)
    return _match_segments(tuple(pat.split(_SEPARATOR)), tuple(name.split(_SEPARATOR)))


def _normalise_rules(rules: object) -> list[GlobRule]:
    if isinstance(rules, (str, bytes, GlobRule)) or not isinstance(rules, Sequence):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    return [compile_rule(rule) for rule in rules]


def _normalise_paths(paths: object) -> list[str]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError(f"paths must be an iterable of str, not {type(paths).__name__}")
    return [validate_path(p) for p in paths]


def path_glob(rules: Sequence[RuleLike], paths: Iterable[str]) -> list[str]:
    """Return the sorted, unique ``paths`` selected by the ordered ``rules``.

    Each path is decided by the last rule that matches it: a positive rule
    selects it and a ``!`` rule drops it.  Paths matched by no rule are not
    selected.  An empty ``rules`` list selects nothing.  The result is sorted
    by code point, so the output is independent of input order.
    """
    compiled = _normalise_rules(rules)
    selected: set[str] = set()
    for path in sorted(set(_normalise_paths(paths))):
        decision = False
        for rule in compiled:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.add(path)
    return sorted(selected)
