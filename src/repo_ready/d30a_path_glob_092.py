"""POSIX-style glob matching for repository-relative paths (variant d30a-092).

Patterns and paths are slash-separated and relative to the repository root.
Both are validated strictly: absolute paths, empty segments, ``.`` and ``..``
segments (traversal), NUL characters and backslashes are rejected.

Pattern syntax, one path segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` exactly one.
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it and ``a-z`` denotes a range.  An unclosed set is an error.
* ``\\x`` matches the literal character ``x``.
* ``**`` must be a whole segment and matches zero or more whole segments.
* As in POSIX pathname expansion, a leading ``.`` in a path segment must be
  matched explicitly: ``*``, ``?``, ``[...]`` and ``**`` never match it.

Rules may be negated with a leading ``!``.  :func:`select_paths` applies rules
in order and the last rule that matches a path decides whether it is selected
(gitignore style), so ``["src/**", "!src/gen/**"]`` selects ``src`` files
except generated ones.  The result is sorted and free of duplicates.

Wrong argument types raise :class:`TypeError`; malformed values raise
:class:`PathGlobError`, a :class:`ValueError` subclass.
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
    "parse_rules",
    "select_paths",
    "validate_path",
    "validate_pattern",
]

RECURSIVE_SEGMENT = "**"
NEGATION_PREFIX = "!"
_ESCAPE = "\\"
_SEPARATOR = "/"
_NEGATED_SET_MARKERS = frozenset("!^")


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)


@dataclass(frozen=True)
class _Segment:
    """One compiled pattern segment."""

    recursive: bool
    matcher: re.Pattern[str] | None
    explicit_dot: bool

    def matches(self, name: str) -> bool:
        if self.matcher is None:
            raise AssertionError("recursive segments do not match single names")
        if name.startswith(".") and not self.explicit_dot:
            return False
        return self.matcher.fullmatch(name) is not None


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_common(value: str, what: str) -> None:
    if value == "":
        raise PathGlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative: {value!r}")
    if _ESCAPE in value and what == "path":
        raise PathGlobError(f"path must not contain backslashes: {value!r}")


def _split(value: str, what: str) -> tuple[str, ...]:
    segments = tuple(value.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {value!r}")
    return segments


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative path, else raise."""
    _require_str(path, "path")
    _check_common(path, "path")
    _split(path, "path")
    return path


def validate_pattern(pattern: str) -> str:
    """Return ``pattern`` unchanged if it is a well-formed glob, else raise."""
    _require_str(pattern, "pattern")
    _check_common(pattern, "pattern")
    for segment in _split(pattern, "pattern"):
        if segment != RECURSIVE_SEGMENT and RECURSIVE_SEGMENT in segment:
            raise PathGlobError(f"'**' must be a whole path segment: {pattern!r}")
    _compile_pattern(pattern)
    return pattern


def parse_rule(text: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    _require_str(text, "rule")
    negated = text.startswith(NEGATION_PREFIX)
    body = text[len(NEGATION_PREFIX):] if negated else text
    return GlobRule(pattern=body, negated=negated)


def parse_rules(texts: Sequence[str]) -> tuple[GlobRule, ...]:
    """Parse a sequence of rule strings, keeping their order."""
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("rules must be a sequence of str")
    return tuple(parse_rule(text) for text in texts)


def match_path(pattern: str, path: str) -> bool:
    """Return whether the glob ``pattern`` matches the relative ``path``."""
    validate_pattern(pattern)
    validate_path(path)
    return _matches(_compile_pattern(pattern), _split(path, "path"))


def select_paths(
    rules: Iterable[str | GlobRule],
    paths: Iterable[str],
) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by ordered ``rules``.

    Every path is validated, even when no rule matches it.  A path starts
    unselected; each matching rule sets it to selected (plain rule) or
    unselected (negated rule), and the last matching rule wins.
    """
    if isinstance(rules, (str, bytes)):
        raise TypeError("rules must be an iterable of str or GlobRule, not a string")
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of str, not a string")

    compiled: list[tuple[tuple[_Segment, ...], bool]] = []
    for rule in rules:
        if isinstance(rule, str):
            rule = parse_rule(rule)
        elif not isinstance(rule, GlobRule):
            raise TypeError(f"rule must be str or GlobRule, not {type(rule).__name__}")
        compiled.append((_compile_pattern(rule.pattern), rule.negated))

    selected: set[str] = set()
    for path in paths:
        validate_path(path)
        segments = _split(path, "path")
        state = False
        for pattern_segments, negated in compiled:
            if _matches(pattern_segments, segments):
                state = not negated
        if state:
            selected.add(path)
    return tuple(sorted(selected))


def _matches(pattern: tuple[_Segment, ...], path: tuple[str, ...]) -> bool:
    """Match compiled segments against path segments without recursion.

    ``reach`` holds every count of path segments the pattern prefix can
    consume so far, which keeps ``**`` linear rather than exponential.
    """
    count = len(path)
    reach = {0}
    for segment in pattern:
        following: set[int] = set()
        for start in reach:
            if segment.recursive:
                end = start
                following.add(end)
                while end < count and not path[end].startswith("."):
                    end += 1
                    following.add(end)
            elif start < count and segment.matches(path[start]):
                following.add(start + 1)
        if not following:
            return False
        reach = following
    return count in reach


@lru_cache(maxsize=1024)
def _compile_pattern(pattern: str) -> tuple[_Segment, ...]:
    compiled: list[_Segment] = []
    for text in pattern.split(_SEPARATOR):
        if text == RECURSIVE_SEGMENT:
            compiled.append(_Segment(recursive=True, matcher=None, explicit_dot=False))
            continue
        tokens = _tokenize(text, pattern)
        regex = "".join(token_regex for _, token_regex in tokens)
        explicit_dot = tokens[0][0]
        compiled.append(
            _Segment(
                recursive=False,
                matcher=re.compile(regex, re.DOTALL),
                explicit_dot=explicit_dot,
            )
        )
    return tuple(compiled)


def _tokenize(segment: str, pattern: str) -> list[tuple[bool, str]]:
    """Translate one segment into ``(is_literal_dot, regex)`` tokens."""
    tokens: list[tuple[bool, str]] = []
    index = 0
    length = len(segment)
    while index < length:
        char = segment[index]
        if char == _ESCAPE:
            if index + 1 >= length:
                raise PathGlobError(f"dangling escape in pattern {pattern!r}")
            literal = segment[index + 1]
            tokens.append((literal == ".", re.escape(literal)))
            index += 2
        elif char == "*":
            tokens.append((False, "[^/]*"))
            index += 1
        elif char == "?":
            tokens.append((False, "[^/]"))
            index += 1
        elif char == "[":
            regex, index = _parse_set(segment, index, pattern)
            tokens.append((False, regex))
        else:
            tokens.append((char == ".", re.escape(char)))
            index += 1
    return tokens


def _parse_set(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Parse the ``[...]`` set beginning at ``start``; return regex and next index."""
    length = len(segment)
    index = start + 1
    negated = index < length and segment[index] in _NEGATED_SET_MARKERS
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index >= length:
            raise PathGlobError(f"unclosed '[' in pattern {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            index += 1
            break
        first = False
        low, index = _set_char(segment, index, pattern)
        high = low
        if index + 1 < length and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _set_char(segment, index + 1, pattern)
            if high < low:
                raise PathGlobError(f"reversed range in pattern {pattern!r}")
        members.append(re.escape(low) if low == high else f"{re.escape(low)}-{re.escape(high)}")
    if not members:
        raise PathGlobError(f"empty set in pattern {pattern!r}")
    prefix = "^" if negated else ""
    return f"[{prefix}{''.join(members)}]", index


def _set_char(segment: str, index: int, pattern: str) -> tuple[str, int]:
    """Read one set member at ``index``, honouring backslash escapes."""
    if segment[index] == _ESCAPE:
        if index + 1 >= len(segment):
            raise PathGlobError(f"dangling escape in pattern {pattern!r}")
        return segment[index + 1], index + 2
    return segment[index], index + 1
