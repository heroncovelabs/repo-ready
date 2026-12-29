"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Paths are relative, ``/``-separated and normalized: they must not be empty,
absolute, contain empty, ``.`` or ``..`` segments, a trailing ``/``, NUL or
other control characters, or a backslash.  Patterns follow the same rules but
may also use the wildcards ``*``, ``?`` and ``[...]``, which never cross a
``/``.  A segment that is exactly ``**`` matches zero or more path segments.

As in POSIX shells without ``dotglob``, a wildcard (including ``**``) never
matches a segment that starts with ``.`` unless the pattern segment starts
with ``.`` itself.

Rules are evaluated in order and the last matching rule decides, so a rule
written as ``"!pattern"`` removes paths that an earlier rule selected.  The
selected paths are returned as a sorted tuple without duplicates.

Errors: wrong Python types raise :class:`TypeError`; well-typed values with
invalid content raise :class:`PathGlobError`, a :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "MAX_PATH_LENGTH",
    "PathGlobError",
    "GlobRule",
    "parse_rule",
    "parse_rules",
    "validate_path",
    "validate_pattern",
    "match_path",
    "select_paths",
]

MAX_PATH_LENGTH = 4096
_RECURSIVE = "**"
_WILDCARDS = frozenset("*?[")
_FORBIDDEN = frozenset("\\")
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised when a path, pattern or rule has invalid content."""


@dataclass(frozen=True)
class GlobRule:
    """A validated pattern plus whether it removes (``negated``) matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if type(self.negated) is not bool:
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)


def _check_text(value: object, label: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{label} must not be empty")
    if len(value) > MAX_PATH_LENGTH:
        raise PathGlobError(f"{label} is longer than {MAX_PATH_LENGTH} characters")
    for ch in value:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathGlobError(f"{label} contains a control character: {ord(ch):#04x}")
        if ch in _FORBIDDEN:
            raise PathGlobError(f"{label} contains a backslash: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{label} must be relative: {value!r}")
    if value.endswith("/"):
        raise PathGlobError(f"{label} must not end with '/': {value!r}")
    return value


def _check_segments(value: str, label: str, allow_wildcards: bool) -> tuple[str, ...]:
    segments = tuple(value.split("/"))
    for seg in segments:
        if seg == "":
            raise PathGlobError(f"{label} has an empty segment: {value!r}")
        if seg == ".":
            raise PathGlobError(f"{label} has a '.' segment: {value!r}")
        if seg == "..":
            raise PathGlobError(f"{label} traverses upwards with '..': {value!r}")
        if not allow_wildcards:
            if any(ch in _WILDCARDS for ch in seg):
                raise PathGlobError(f"{label} must not contain wildcards: {value!r}")
            continue
        if _RECURSIVE in seg and seg != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole segment: {value!r}")
        _check_brackets(seg, value)
    return segments


def _check_brackets(seg: str, value: str) -> None:
    i = 0
    while i < len(seg):
        if seg[i] == "[":
            start = i + 1
            if start < len(seg) and seg[start] == "!":
                start += 1
            if start < len(seg) and seg[start] == "]":
                start += 1
            end = seg.find("]", start)
            if end == -1:
                raise PathGlobError(f"unclosed '[' in pattern: {value!r}")
            i = end + 1
        else:
            i += 1


def validate_path(path: object) -> str:
    """Return ``path`` if it is a normalized relative path, else raise."""
    value = _check_text(path, "path")
    _check_segments(value, "path", allow_wildcards=False)
    return value


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob pattern, else raise."""
    value = _check_text(pattern, "pattern")
    _check_segments(value, "pattern", allow_wildcards=True)
    return value


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if type(text) is not str:
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(pattern=text[len(_NEGATION):], negated=True)
    return GlobRule(pattern=text, negated=False)


def parse_rules(rules: Iterable[object]) -> tuple[GlobRule, ...]:
    """Parse a sequence of rule strings (``GlobRule`` values are kept as-is)."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of rule strings")
    parsed: list[GlobRule] = []
    for item in rules:
        if type(item) is GlobRule:
            parsed.append(item)
        else:
            parsed.append(parse_rule(item))
    return tuple(parsed)


def _segment_matches(pattern_seg: str, name: str) -> bool:
    if name.startswith(".") and not pattern_seg.startswith("."):
        return False
    if _WILDCARDS.isdisjoint(pattern_seg):
        return pattern_seg == name
    return fnmatchcase(name, pattern_seg)


def _match_segments(pat: tuple[str, ...], segs: tuple[str, ...]) -> bool:
    """Set-based matcher: ``states`` holds pattern indices consumed so far."""
    n = len(pat)

    def close(states: set[int]) -> set[int]:
        # A "**" may match zero segments, so its successor is also reachable.
        for i in range(n):
            if i in states and pat[i] == _RECURSIVE:
                states.add(i + 1)
        return states

    states = close({0})
    for name in segs:
        nxt: set[int] = set()
        for i in states:
            if i >= n:
                continue
            if pat[i] == _RECURSIVE:
                if not name.startswith("."):
                    nxt.add(i)
            elif _segment_matches(pat[i], name):
                nxt.add(i + 1)
        states = close(nxt)
        if not states:
            return False
    return n in states


def match_path(pattern: str, path: str) -> bool:
    """Return True when the normalized ``path`` matches ``pattern``."""
    pat_text = validate_pattern(pattern)
    path_text = validate_path(path)
    return _match_segments(tuple(pat_text.split("/")), tuple(path_text.split("/")))


def select_paths(paths: Iterable[object], rules: Iterable[object]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    Each rule is a pattern string (``"!"`` prefix negates) or a
    :class:`GlobRule`.  A path is selected when the last rule matching it is
    not negated; with no matching rule it is not selected.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of path strings")
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of rule strings")
    parsed = parse_rules(rules)
    compiled = [(tuple(r.pattern.split("/")), r.negated) for r in parsed]

    selected: set[str] = set()
    for raw in paths:
        path = validate_path(raw)
        segs = tuple(path.split("/"))
        decision = False
        for pat, negated in compiled:
            if _match_segments(pat, segs):
                decision = not negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected))
