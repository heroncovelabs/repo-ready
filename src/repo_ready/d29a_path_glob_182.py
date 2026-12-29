"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Variant d29a-182 of the ``path_glob`` utility.  Standard library only.

Pattern syntax (matched against whole relative POSIX paths):

* ``*`` matches any run of characters inside one segment (never ``/``).
* ``?`` matches exactly one character inside one segment.
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  the set, ``a-z`` denotes a range, and ``]`` is literal when first.
* ``\\x`` matches the character ``x`` literally.
* ``**`` as a whole segment matches zero or more whole segments, so ``a/**``
  matches ``a``, ``a/b`` and ``a/b/c``, and ``**/x`` matches ``x`` and ``a/x``.
  ``**`` combined with other characters inside one segment is rejected.

Paths and patterns are relative POSIX paths: no leading ``/``, no empty,
``.`` or ``..`` segments, no trailing ``/`` and no NUL characters.  Anything
else raises :class:`PathGlobError` instead of silently matching.

Rules may be negated with a leading ``!``.  :func:`select_paths` applies an
ordered list of rules to a set of paths: the last rule that matches a path
decides its fate, so a positive rule includes the path and a negated rule
removes it.  Paths matched by no rule are excluded.  Results are sorted by
code point and de-duplicated, so the output never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "select_paths",
    "validate_path",
    "validate_pattern",
]

_SEPARATOR = "/"
_RECURSIVE = "**"
_NEGATION = "!"
_ESCAPE = "\\"
_ANY_RUN = "[^/]*"
_ANY_ONE = "[^/]"


class PathGlobError(ValueError):
    """Raised for malformed patterns, malformed paths or malformed rules."""


@dataclass(frozen=True)
class GlobRule:
    """One ordered selection rule: a glob ``pattern`` and whether it negates."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise TypeError("GlobRule.pattern must be a str")
        if type(self.negated) is not bool:
            raise TypeError("GlobRule.negated must be a bool")
        validate_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True when this rule's pattern matches ``path``."""
        return match_path(self.pattern, path)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a clean relative POSIX path.

    Raises :class:`TypeError` for non-``str`` values and :class:`PathGlobError`
    for empty, absolute, traversing or otherwise malformed paths.
    """
    _check_text(path, "path")
    _check_structure(path, "path")
    for segment in path.split(_SEPARATOR):
        if segment in ("", ".", ".."):
            raise PathGlobError(f"path has an invalid segment {segment!r}: {path!r}")
    return path


def validate_pattern(pattern: str) -> str:
    """Return ``pattern`` unchanged if it is a well-formed glob pattern.

    Raises :class:`TypeError` for non-``str`` values and :class:`PathGlobError`
    for empty, absolute, traversing or malformed patterns.
    """
    _check_text(pattern, "pattern")
    _check_structure(pattern, "pattern")
    for segment in pattern.split(_SEPARATOR):
        if segment in ("", ".", ".."):
            raise PathGlobError(f"pattern has an invalid segment {segment!r}: {pattern!r}")
        if segment != _RECURSIVE:
            _compile_segment(segment)
    return pattern


def parse_rule(text: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    _check_text(text, "rule")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION):], negated=True)
    return GlobRule(text, negated=False)


def match_path(pattern: str, path: str) -> bool:
    """Return True if the whole ``path`` matches the glob ``pattern``."""
    validate_pattern(pattern)
    validate_path(path)
    return _match_segments(pattern.split(_SEPARATOR), path.split(_SEPARATOR))


def select_paths(
    rules: Iterable[str | GlobRule],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` selected by the ordered ``rules``.

    Each rule is a pattern string (``"!"`` prefix negates) or a
    :class:`GlobRule`.  For every path the last matching rule decides; a path
    matched by no rule is not selected.  Empty ``rules`` or ``paths`` yield an
    empty tuple.
    """
    parsed = tuple(_as_rule(item) for item in _as_iterable(rules, "rules"))
    candidates = sorted({validate_path(p) for p in _as_iterable(paths, "paths")})
    selected: list[str] = []
    for path in candidates:
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)


# ---------------------------------------------------------------------------
# internals


def _check_text(value: object, label: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if "\x00" in value:
        raise PathGlobError(f"{label} must not contain NUL characters")
    if not value:
        raise PathGlobError(f"{label} must not be empty")


def _check_structure(value: str, label: str) -> None:
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{label} must be relative, not absolute: {value!r}")
    if value.endswith(_SEPARATOR):
        raise PathGlobError(f"{label} must not end with '/': {value!r}")


def _as_iterable(value: object, label: str) -> Iterable[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise TypeError(f"{label} must be an iterable of str, not {type(value).__name__}")
    return value


def _as_rule(item: object) -> GlobRule:
    if isinstance(item, GlobRule):
        return item
    if type(item) is str:
        return parse_rule(item)
    raise TypeError(f"rule must be a str or GlobRule, not {type(item).__name__}")


@lru_cache(maxsize=1024)
def _compile_segment(segment: str) -> re.Pattern[str]:
    """Translate one pattern segment (no ``/``) into an anchored regex."""
    if _RECURSIVE in segment and segment != _RECURSIVE:
        raise PathGlobError(f"'**' must be a whole path segment: {segment!r}")
    parts: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            parts.append(_ANY_RUN)
            i += 1
        elif ch == "?":
            parts.append(_ANY_ONE)
            i += 1
        elif ch == "[":
            regex, i = _compile_class(segment, i)
            parts.append(regex)
        elif ch == _ESCAPE:
            if i + 1 >= n:
                raise PathGlobError(f"trailing backslash in segment {segment!r}")
            parts.append(re.escape(segment[i + 1]))
            i += 2
        else:
            parts.append(re.escape(ch))
            i += 1
    return re.compile("".join(parts), re.DOTALL)


def _compile_class(segment: str, start: int) -> tuple[str, int]:
    """Parse a bracket expression beginning at ``segment[start] == '['``."""
    n = len(segment)
    i = start + 1
    negate = False
    if i < n and segment[i] in "!^":
        negate = True
        i += 1
    body: list[str] = []
    first = True
    while True:
        if i >= n:
            raise PathGlobError(f"unclosed '[' in segment {segment!r}")
        ch = segment[i]
        if ch == "]" and not first:
            i += 1
            break
        first = False
        if ch == _ESCAPE:
            if i + 1 >= n:
                raise PathGlobError(f"trailing backslash in segment {segment!r}")
            body.append(_class_escape(segment[i + 1]))
            i += 2
            continue
        if i + 2 < n and segment[i + 1] == "-" and segment[i + 2] != "]":
            low, high = ch, segment[i + 2]
            if low > high:
                raise PathGlobError(f"reversed range {low}-{high} in segment {segment!r}")
            body.append(f"{_class_escape(low)}-{_class_escape(high)}")
            i += 3
            continue
        body.append(_class_escape(ch))
        i += 1
    if not body:
        raise PathGlobError(f"empty bracket expression in segment {segment!r}")
    prefix = "^" if negate else ""
    return f"[{prefix}{''.join(body)}]", i


def _class_escape(ch: str) -> str:
    return "\\" + ch if ch in "\\]^[-" else ch


def _match_segments(pattern: list[str], path: list[str]) -> bool:
    """Match pattern segments against path segments without recursion.

    ``states`` holds every path-segment index the pattern prefix can consume.
    """
    total = len(path)
    states: set[int] = {0}
    for seg in pattern:
        if not states:
            return False
        if seg == _RECURSIVE:
            states = set(range(min(states), total + 1))
            continue
        regex = _compile_segment(seg)
        states = {
            s + 1
            for s in states
            if s < total and regex.fullmatch(path[s]) is not None
        }
    return total in states
