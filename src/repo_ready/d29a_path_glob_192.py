"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and paths are relative, ``/``-separated strings.  Matching works one
segment at a time:

* ``*`` matches any run of characters inside one segment, ``?`` matches one.
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it.  An unterminated bracket is an error.
* ``\\x`` matches the literal character ``x``.
* A segment that is exactly ``**`` matches zero or more whole segments.

A pattern prefixed with ``!`` is a negation rule.  Rules are applied in order
and the last rule that matches a path decides whether it is kept, so a later
negation can carve exceptions out of an earlier positive rule.

Malformed patterns and paths raise :class:`GlobError` (a ``ValueError``); wrong
types raise ``TypeError``.  Absolute paths, empty segments, ``.`` and ``..``
segments are rejected so no path can escape the root it is matched against.
Results are returned as a sorted tuple of unique paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobError",
    "GlobRule",
    "parse_rule",
    "glob_match",
    "match_paths",
    "sort_paths",
]

_SEP = "/"
_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, malformed paths or invalid rule sets."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if value == "":
        raise GlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL characters")
    return value


def _check_path(path: object) -> str:
    text = _check_text(path, "path")
    if text.startswith(_SEP):
        raise GlobError(f"path must be relative, got {text!r}")
    for segment in text.split(_SEP):
        if segment == "":
            raise GlobError(f"path has an empty segment: {text!r}")
        if segment == "..":
            raise GlobError(f"path traversal is not allowed: {text!r}")
        if segment == ".":
            raise GlobError(f"path must not contain '.' segments: {text!r}")
    return text


def _compile_segment(segment: str, pattern: str) -> re.Pattern[str]:
    """Translate one pattern segment into an anchored regular expression."""
    parts: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            # Consecutive stars inside a segment behave like a single star.
            while i + 1 < n and segment[i + 1] == "*":
                i += 1
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        elif ch == "\\":
            if i + 1 >= n:
                raise GlobError(f"pattern ends with a dangling escape: {pattern!r}")
            i += 1
            parts.append(re.escape(segment[i]))
        elif ch == "[":
            i, cls = _parse_class(segment, i, pattern)
            parts.append(cls)
            continue
        else:
            parts.append(re.escape(ch))
        i += 1
    return re.compile("".join(parts) + r"\Z", re.DOTALL)


def _parse_class(segment: str, start: int, pattern: str) -> tuple[int, str]:
    """Parse the bracket expression starting at ``segment[start] == '['``."""
    i = start + 1
    n = len(segment)
    negate = False
    if i < n and segment[i] in "!^":
        negate = True
        i += 1
    items: list[str] = []
    first = True
    while True:
        if i >= n:
            raise GlobError(f"unterminated '[' in pattern: {pattern!r}")
        ch = segment[i]
        if ch == "]" and not first:
            i += 1
            break
        first = False
        if ch == "\\":
            i += 1
            if i >= n:
                raise GlobError(f"pattern ends with a dangling escape: {pattern!r}")
            ch = segment[i]
        # Range such as a-z; a '-' right before ']' is a literal.
        if i + 2 < n and segment[i + 1] == "-" and segment[i + 2] != "]":
            hi = segment[i + 2]
            if hi == "\\":
                if i + 3 >= n:
                    raise GlobError(f"pattern ends with a dangling escape: {pattern!r}")
                hi = segment[i + 3]
                i += 1
            if ord(hi) < ord(ch):
                raise GlobError(f"invalid range {ch}-{hi} in pattern: {pattern!r}")
            items.append(f"{re.escape(ch)}-{re.escape(hi)}")
            i += 3
        else:
            items.append(re.escape(ch))
            i += 1
    body = "".join(items)
    return i, f"[{'^' if negate else ''}{body}]"


@lru_cache(maxsize=1024)
def _compile_pattern(pattern: str) -> tuple[tuple[str, re.Pattern[str] | None], ...]:
    """Split a validated pattern into segments; ``None`` marks ``**``."""
    if pattern.startswith(_SEP):
        raise GlobError(f"pattern must be relative: {pattern!r}")
    compiled: list[tuple[str, re.Pattern[str] | None]] = []
    for segment in pattern.split(_SEP):
        if segment == "":
            raise GlobError(f"pattern has an empty segment: {pattern!r}")
        if segment == "..":
            raise GlobError(f"pattern traversal is not allowed: {pattern!r}")
        if segment == ".":
            raise GlobError(f"pattern must not contain '.' segments: {pattern!r}")
        if segment == _RECURSIVE:
            compiled.append((segment, None))
        else:
            compiled.append((segment, _compile_segment(segment, pattern)))
    return tuple(compiled)


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise TypeError("negated must be bool")
        _check_text(self.pattern, "pattern")
        _compile_pattern(self.pattern)  # raises GlobError when malformed

    def matches(self, path: str) -> bool:
        """Return True when this rule's pattern matches ``path``."""
        return glob_match(self.pattern, path)


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    raw = _check_text(text, "rule")
    negated = raw.startswith(_NEGATION)
    pattern = raw[1:] if negated else raw
    if pattern == "":
        raise GlobError(f"negation rule has no pattern: {raw!r}")
    return GlobRule(pattern=pattern, negated=negated)


def glob_match(pattern: object, path: object) -> bool:
    """Return True when ``path`` matches ``pattern`` (no negation handling)."""
    pat = _check_text(pattern, "pattern")
    segments = _compile_pattern(pat)
    parts = tuple(_check_path(path).split(_SEP))
    return _match_segments(segments, parts)


def _match_segments(
    segments: tuple[tuple[str, re.Pattern[str] | None], ...],
    parts: tuple[str, ...],
) -> bool:
    # Iterative DP over (pattern index, path index); avoids deep recursion.
    m, n = len(segments), len(parts)
    reach = [[False] * (n + 1) for _ in range(m + 1)]
    reach[0][0] = True
    for i in range(m):
        _, rx = segments[i]
        for j in range(n + 1):
            if not reach[i][j]:
                continue
            if rx is None:  # '**' consumes zero or more segments
                for k in range(j, n + 1):
                    reach[i + 1][k] = True
            elif j < n and rx.match(parts[j]):
                reach[i + 1][j + 1] = True
    return reach[m][n]


def match_paths(patterns: Iterable[object], paths: Iterable[object]) -> tuple[str, ...]:
    """Return the sorted, unique paths kept by the ordered ``patterns``.

    Each entry of ``patterns`` is a rule string, optionally prefixed with ``!``
    or an already-parsed :class:`GlobRule`.  The last rule matching a path
    decides it; paths matched by no rule are dropped.  Every pattern and every
    path is validated, even when it would not change the result.
    """
    rules = _as_rules(patterns)
    candidates = _as_paths(paths)
    kept: set[str] = set()
    for path in candidates:
        parts = tuple(path.split(_SEP))
        decision = False
        for rule in rules:
            if _match_segments(_compile_pattern(rule.pattern), parts):
                decision = not rule.negated
        if decision:
            kept.add(path)
    return tuple(sorted(kept))


def sort_paths(paths: Iterable[object]) -> tuple[str, ...]:
    """Return unique, validated paths in deterministic (code point) order."""
    return tuple(sorted(set(_as_paths(paths))))


def _as_rules(patterns: object) -> tuple[GlobRule, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise TypeError("patterns must be an iterable of rule strings or GlobRule")
    rules: list[GlobRule] = []
    for item in patterns:
        if isinstance(item, GlobRule):
            rules.append(item)
        else:
            rules.append(parse_rule(item))
    return tuple(rules)


def _as_paths(paths: object) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of path strings")
    checked: list[str] = []
    for item in paths:
        checked.append(_check_path(item))
    return tuple(checked)
