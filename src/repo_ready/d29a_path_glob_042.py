"""POSIX-style glob matching for repository-relative paths (variant d29a-042).

Only the standard library is used.  Paths and patterns are ``/``-separated,
relative, and normalised: no leading ``/``, no empty segments, no ``.`` or
``..`` segments, and no NUL characters.  Anything else raises
``PathGlobError`` instead of being silently skipped.

Pattern syntax (per segment, as in POSIX ``fnmatch``/``glob``):

- ``*`` matches any run of characters within one segment;
- ``?`` matches exactly one character within one segment;
- ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it, and ``a-z`` denotes a range;
- ``\\x`` matches the character ``x`` literally;
- a segment that is exactly ``**`` matches zero or more whole segments.

Wildcards never match a leading ``.`` in a path segment unless the pattern
segment itself starts with a literal ``.`` (POSIX hidden-file rule).

A pattern prefixed with ``!`` is a negation rule.  ``select_paths`` applies
rules in order: the last rule that matches a path decides whether it is
selected, and a path matched by no rule is not selected.  Results are
de-duplicated and sorted by code point, so equal inputs always give equal
output.

Error contract: wrong Python types raise ``TypeError``; malformed text values
raise ``PathGlobError`` (a ``ValueError`` subclass).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "match_path",
    "parse_rule",
    "select_paths",
]

_NEGATION_PREFIX = "!"
_SEPARATOR = "/"
_DOUBLE_STAR = "**"


class PathGlobError(ValueError):
    """Raised for malformed patterns, unsafe or non-normalised paths, and bad rules."""


@dataclass(frozen=True)
class GlobRule:
    """One validated pattern.  ``negated`` rules exclude matching paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError("GlobRule.pattern must be str")
        if not isinstance(self.negated, bool):
            raise TypeError("GlobRule.negated must be bool")
        _check_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignores ``negated``)."""
        return match_path(self.pattern, path)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` such as ``"src/**/*.py"`` or ``"!build/**"`` into a ``GlobRule``."""
    if not isinstance(text, str):
        raise TypeError("pattern must be str")
    negated = text.startswith(_NEGATION_PREFIX)
    body = text[len(_NEGATION_PREFIX):] if negated else text
    return GlobRule(pattern=body, negated=negated)


def match_path(pattern: str, path: str) -> bool:
    """Return True when the normalised relative ``path`` matches ``pattern``.

    ``pattern`` must not carry a ``!`` negation prefix; use ``parse_rule`` for that.
    """
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise TypeError("pattern and path must be str")
    _check_pattern(pattern)
    _check_path(path)
    return _segments_match(tuple(pattern.split(_SEPARATOR)), tuple(path.split(_SEPARATOR)))


def select_paths(
    patterns: Sequence[str | GlobRule],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``patterns``.

    ``patterns`` is a sequence of pattern strings (``!`` prefix allowed) or
    ``GlobRule`` objects.  For each path the last matching rule decides; a
    positive rule selects it, a negated rule excludes it, and no match excludes it.
    Every path is validated, so one traversal or malformed entry raises
    ``PathGlobError`` rather than being dropped.
    """
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("patterns must be a sequence of str or GlobRule")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str")

    rules = tuple(_coerce_rule(item) for item in patterns)
    selected: set[str] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("each path must be str")
        _check_path(path)
        decision = False
        for rule in rules:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected))


def _coerce_rule(item: object) -> GlobRule:
    if isinstance(item, GlobRule):
        return item
    if isinstance(item, str):
        return parse_rule(item)
    raise TypeError("each pattern must be str or GlobRule")


def _check_pattern(pattern: str) -> None:
    if pattern == "":
        raise PathGlobError("pattern must not be empty")
    _check_segments(pattern, "pattern")
    if pattern == _NEGATION_PREFIX:
        raise PathGlobError("pattern must not be only a negation prefix")
    # Compile every segment now so bad brackets/escapes fail at validation time.
    for segment in pattern.split(_SEPARATOR):
        if segment != _DOUBLE_STAR:
            _segment_regex(segment)


def _check_path(path: str) -> None:
    if path == "":
        raise PathGlobError("path must not be empty")
    _check_segments(path, "path")


def _check_segments(text: str, what: str) -> None:
    if "\x00" in text:
        raise PathGlobError(f"{what} must not contain NUL")
    if text.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative, not absolute")
    for segment in text.split(_SEPARATOR):
        if segment == "":
            raise PathGlobError(f"{what} must not contain empty segments")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain '.' or '..' segments")


def _segments_match(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    """Iterative set-of-positions matcher; avoids recursion depth limits."""
    total = len(segments)
    reach: set[int] = {0}
    for pat in pattern:
        nxt: set[int] = set()
        if pat == _DOUBLE_STAR:
            for start in reach:
                pos = start
                nxt.add(pos)
                while pos < total and not segments[pos].startswith("."):
                    pos += 1
                    nxt.add(pos)
        else:
            regex = _segment_regex(pat)
            hidden_ok = _allows_leading_dot(pat)
            for pos in reach:
                if pos < total and (hidden_ok or not segments[pos].startswith(".")):
                    if regex.fullmatch(segments[pos]):
                        nxt.add(pos + 1)
        reach = nxt
        if not reach:
            return False
    return total in reach


def _allows_leading_dot(pat: str) -> bool:
    return pat.startswith(".") or pat.startswith("\\.")


@lru_cache(maxsize=4096)
def _segment_regex(segment: str) -> re.Pattern[str]:
    """Translate one pattern segment (no ``/``) into a compiled regex."""
    parts: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        elif ch == "\\":
            if i + 1 >= n:
                raise PathGlobError("pattern ends with a dangling backslash")
            i += 1
            parts.append(re.escape(segment[i]))
        elif ch == "[":
            cls, i = _parse_class(segment, i)
            parts.append(cls)
            continue
        else:
            parts.append(re.escape(ch))
        i += 1
    try:
        return re.compile("".join(parts), re.DOTALL)
    except re.error as exc:
        raise PathGlobError(f"invalid pattern segment: {exc}") from None


def _parse_class(segment: str, start: int) -> tuple[str, int]:
    """Parse a bracket expression beginning at ``segment[start] == '['``.

    Returns the regex character class and the index just past the closing ``]``.
    """
    n = len(segment)
    i = start + 1
    negate = False
    if i < n and segment[i] in "!^":
        negate = True
        i += 1
    items: list[str] = []
    first = True
    while True:
        if i >= n:
            raise PathGlobError("unclosed '[' in pattern")
        ch = segment[i]
        if ch == "]" and not first:
            i += 1
            break
        first = False
        if ch == "\\":
            if i + 1 >= n:
                raise PathGlobError("pattern ends with a dangling backslash")
            items.append(re.escape(segment[i + 1]))
            i += 2
            continue
        if ch == "-" and items and i + 1 < n and segment[i + 1] != "]":
            items.append("-")
            i += 1
            continue
        items.append(re.escape(ch) if ch not in "-" else "\\-")
        i += 1
    if not items:
        raise PathGlobError("empty bracket expression in pattern")
    body = "".join(items)
    return ("[^" if negate else "[") + body + "]", i
