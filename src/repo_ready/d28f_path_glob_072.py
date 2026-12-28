"""POSIX-style path globbing with ``**``, negation rules and deterministic output.

Paths and patterns are repository-relative POSIX paths: ``/`` separates
segments, and backslashes, control characters and NUL are rejected outright.

Pattern syntax (per segment):

* ``*`` matches any run of characters, ``?`` exactly one character.
* ``[abc]``, ``[a-z]`` and ``[!abc]`` match one character from a set or range.
  An unclosed bracket is an error.
* A segment that is exactly ``**`` matches zero or more whole segments.
  ``**`` mixed with other characters in one segment is an error.
* As in POSIX pathname expansion, a wildcard never matches a leading ``.`` in a
  path segment; a segment must start with a literal ``.`` in the pattern to
  match a hidden name, and ``**`` never descends into hidden segments.

Rules are evaluated in order and the last matching rule decides (gitignore
style). A rule written as ``"!pattern"`` (or a :class:`GlobRule` with
``negated=True``) removes paths that earlier rules selected. Paths that no rule
selects are not returned.

Traversal is rejected: absolute paths, ``..`` segments and empty or ``.``
segments raise :class:`PathGlobError` in both patterns and paths.

Results are always returned as a sorted tuple of unique strings.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "MAX_PATH_LENGTH",
    "MAX_PATTERN_LENGTH",
    "GlobRule",
    "PathGlobError",
    "match_glob",
    "parse_rule",
    "select_paths",
    "validate_path",
    "validate_pattern",
]

MAX_PATTERN_LENGTH = 1024
MAX_PATH_LENGTH = 4096

_RECURSIVE = "**"
_NEGATION_PREFIX = "!"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathGlobError(ValueError):
    """Raised for malformed patterns, malformed paths or malformed rules."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern that either selects (default) or removes paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)


def _check_text(value: object, kind: str, limit: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{kind} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if len(value) > limit:
        raise PathGlobError(f"{kind} longer than {limit} characters")
    for ch in value:
        if ch in _FORBIDDEN_CHARS or ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathGlobError(f"{kind} contains a forbidden character: {ch!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    return value


def _check_segments(value: str, kind: str) -> list[str]:
    segments = value.split("/")
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{kind} has an empty segment: {value!r}")
        if segment == "..":
            raise PathGlobError(f"{kind} escapes the root with '..': {value!r}")
        if segment == ".":
            raise PathGlobError(f"{kind} has a '.' segment: {value!r}")
    return segments


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob, otherwise raise."""
    text = _check_text(pattern, "pattern", MAX_PATTERN_LENGTH)
    for segment in _check_segments(text, "pattern"):
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole segment: {text!r}")
        _segment_regex(segment)  # raises on unclosed or reversed brackets
    return text


def validate_path(path: object) -> str:
    """Return ``path`` if it is a well-formed relative POSIX path, otherwise raise."""
    text = _check_text(path, "path", MAX_PATH_LENGTH)
    _check_segments(text, "path")
    return text


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    if text.startswith(_NEGATION_PREFIX):
        return GlobRule(pattern=text[len(_NEGATION_PREFIX):], negated=True)
    return GlobRule(pattern=text, negated=False)


@lru_cache(maxsize=4096)
def _segment_regex(segment: str) -> re.Pattern[str]:
    """Translate one pattern segment into a compiled regex (cached)."""
    if _RECURSIVE in segment and segment != _RECURSIVE:
        raise PathGlobError(f"'**' must be a whole segment: {segment!r}")
    out: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            out.append(".*")
        elif ch == "?":
            out.append(".")
        elif ch == "[":
            i, cls = _bracket(segment, i)
            out.append(cls)
            continue
        else:
            out.append(re.escape(ch))
        i += 1
    return re.compile("".join(out), re.DOTALL)


def _bracket(segment: str, start: int) -> tuple[int, str]:
    """Translate the bracket expression starting at ``segment[start] == '['``."""
    n = len(segment)
    j = start + 1
    negate = j < n and segment[j] == "!"
    if negate:
        j += 1
    body_start = j
    if j < n and segment[j] == "]":  # a leading ']' is a literal member
        j += 1
    while j < n and segment[j] != "]":
        j += 1
    if j >= n:
        raise PathGlobError(f"unclosed '[' in pattern segment {segment!r}")
    body = segment[body_start:j]
    parts: list[str] = []
    k = 0
    while k < len(body):
        if k + 2 < len(body) and body[k + 1] == "-":
            lo, hi = body[k], body[k + 2]
            if lo > hi:
                raise PathGlobError(f"reversed range in pattern segment {segment!r}")
            parts.append(f"{_class_escape(lo)}-{_class_escape(hi)}")
            k += 3
        else:
            parts.append(_class_escape(body[k]))
            k += 1
    prefix = "^" if negate else ""
    return j + 1, f"[{prefix}{''.join(parts)}]"


def _class_escape(ch: str) -> str:
    return "\\" + ch if ch in "\\]^[-" else ch


def _segment_matches(pattern_segment: str, path_segment: str) -> bool:
    if path_segment.startswith(".") and not pattern_segment.startswith("."):
        return False
    return _segment_regex(pattern_segment).fullmatch(path_segment) is not None


def _match_segments(patterns: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def walk(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(patterns):
            result = j == len(segments)
        elif patterns[i] == _RECURSIVE:
            result = walk(i + 1, j) or (
                j < len(segments)
                and not segments[j].startswith(".")
                and walk(i, j + 1)
            )
        else:
            result = (
                j < len(segments)
                and _segment_matches(patterns[i], segments[j])
                and walk(i + 1, j + 1)
            )
        memo[key] = result
        return result

    return walk(0, 0)


def match_glob(pattern: str, path: str) -> bool:
    """Return True when the relative ``path`` matches the glob ``pattern``."""
    validate_pattern(pattern)
    validate_path(path)
    return _match_segments(tuple(pattern.split("/")), tuple(path.split("/")))


def select_paths(
    rules: Sequence[GlobRule | str],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted unique ``paths`` selected by ``rules``.

    ``rules`` is a sequence whose items are :class:`GlobRule` objects or raw
    strings (parsed with :func:`parse_rule`). Rules are applied in order; the
    last rule that matches a path decides whether it is kept.
    """
    if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
        raise TypeError(f"rules must be a sequence, not {type(rules).__name__}")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError(f"paths must be an iterable of str, not {type(paths).__name__}")

    compiled: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            compiled.append(rule)
        elif isinstance(rule, str):
            compiled.append(parse_rule(rule))
        else:
            raise TypeError(f"rule must be GlobRule or str, not {type(rule).__name__}")

    checked = [validate_path(path) for path in paths]
    selected: set[str] = set()
    for path in checked:
        segments = tuple(path.split("/"))
        keep = False
        for rule in compiled:
            if _match_segments(tuple(rule.pattern.split("/")), segments):
                keep = not rule.negated
        if keep:
            selected.add(path)
    return tuple(sorted(selected))
