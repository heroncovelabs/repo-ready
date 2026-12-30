"""POSIX-style path globbing with ``**``, negation and traversal rejection.

Patterns and paths are ``/``-separated relative POSIX paths.  Each pattern
segment is matched against one path segment using ``fnmatch`` semantics
(``*``, ``?`` and ``[...]``); they never cross ``/``.  A segment that is
exactly ``**`` matches zero or more whole path segments.

A pattern prefixed with ``!`` is a negation rule.  Rules are evaluated in
order and the last rule that matches a path decides whether it is selected
(gitignore-style).  :func:`select_paths` returns the selected paths sorted by
code point, without duplicates.

Malformed values raise :class:`GlobError` (a ``ValueError``); values of the
wrong Python type raise ``TypeError``.  Absolute paths, empty segments and
``.``/``..`` segments are rejected in both patterns and paths, so nothing can
escape the root it is matched against.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobError",
    "GlobRule",
    "MAX_LENGTH",
    "parse_rule",
    "match_path",
    "select_paths",
]

MAX_LENGTH = 4096
"""Maximum length, in characters, of a single pattern or path."""

_SEPARATOR = "/"
_NEGATION = "!"
_RECURSIVE = "**"
_FORBIDDEN_CHARS = frozenset("\x00")


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches.

    ``pattern`` is stored without the ``!`` prefix; ``negated`` records it.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        _check_relative(self.pattern, "pattern")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`, honouring a leading ``!``."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION):], negated=True)
    return GlobRule(text, negated=False)


def match_path(pattern: str, path: str) -> bool:
    """Return True if the relative POSIX ``path`` matches ``pattern``.

    The pattern must not carry a ``!`` prefix; use :func:`parse_rule` and
    :func:`select_paths` for negation.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be str, not {type(pattern).__name__}")
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    _check_relative(pattern, "pattern")
    _check_relative(path, "path")
    return _match_segments(tuple(pattern.split(_SEPARATOR)), tuple(path.split(_SEPARATOR)))


def select_paths(
    rules: Iterable[str | GlobRule],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` selected by the ordered ``rules``.

    Each rule is either a ``str`` (parsed with :func:`parse_rule`) or a
    :class:`GlobRule`.  A path is selected when the last rule matching it is a
    positive rule; paths matched by no rule are not selected.
    """
    if isinstance(rules, str) or isinstance(paths, str):
        raise TypeError("rules and paths must be iterables of str, not str")
    parsed = tuple(_as_rule(rule) for rule in _materialize(rules, "rules"))
    candidates = {_checked_path(path) for path in _materialize(paths, "paths")}
    selected = []
    for path in candidates:
        decision = False
        for rule in parsed:
            if match_path(rule.pattern, path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(sorted(selected))


def _materialize(values: Iterable[object], label: str) -> Sequence[object]:
    try:
        return tuple(values)
    except TypeError:
        raise TypeError(f"{label} must be an iterable") from None


def _as_rule(rule: object) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise TypeError(f"rule must be str or GlobRule, not {type(rule).__name__}")


def _checked_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    _check_relative(path, "path")
    return path


def _check_relative(text: str, label: str) -> None:
    """Reject empty, over-long, absolute, traversing or NUL-containing text."""
    if text == "":
        raise GlobError(f"{label} must not be empty")
    if len(text) > MAX_LENGTH:
        raise GlobError(f"{label} exceeds {MAX_LENGTH} characters")
    if _FORBIDDEN_CHARS & set(text):
        raise GlobError(f"{label} must not contain NUL characters")
    if text.startswith(_SEPARATOR):
        raise GlobError(f"{label} must be relative: {text!r}")
    for segment in text.split(_SEPARATOR):
        if segment == "":
            raise GlobError(f"{label} has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise GlobError(f"{label} must not contain '{segment}' segments: {text!r}")


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Match segment tuples; ``**`` consumes zero or more path segments."""
    # Iterative DP over (pattern index, path index) to avoid recursion limits.
    rows = len(pattern) + 1
    cols = len(path) + 1
    matched = [[False] * cols for _ in range(rows)]
    matched[0][0] = True
    for i in range(1, rows):
        seg = pattern[i - 1]
        if seg == _RECURSIVE:
            matched[i][0] = matched[i - 1][0]
    for i in range(1, rows):
        seg = pattern[i - 1]
        for j in range(1, cols):
            if seg == _RECURSIVE:
                matched[i][j] = matched[i - 1][j] or matched[i][j - 1]
            else:
                matched[i][j] = matched[i - 1][j - 1] and fnmatchcase(path[j - 1], seg)
    return matched[rows - 1][cols - 1]
