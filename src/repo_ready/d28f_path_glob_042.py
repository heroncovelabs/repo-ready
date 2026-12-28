"""POSIX-style path globbing with ``**``, negation rules and traversal rejection.

Patterns and paths are relative, ``/``-separated strings.  Matching follows
POSIX glob conventions:

- ``*`` matches any run of characters within one path segment, ``?`` matches
  exactly one character, and ``[...]`` matches one character from a set or
  range (``[!...]`` / ``[^...]`` negate the set).
- ``\\`` escapes the following character, so ``\\*`` is a literal asterisk.
- ``**`` must be a whole segment; it matches zero or more path segments.
- Wildcards never match a leading ``.`` in a path segment unless the pattern
  segment itself starts with a literal ``.``; ``**`` never descends into a
  hidden segment.

Rules may be negated with a leading ``!``.  Rules are applied in order and the
last rule that matches a path decides whether it is selected; ``\\!`` is a
literal exclamation mark.

Every invalid argument raises ``GlobError``.  Absolute paths, and ``..``
segments in patterns or paths, raise ``TraversalError`` (a ``GlobError``).
Results are always sorted by code point and de-duplicated, so the same inputs
always produce the same tuple.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "MAX_TEXT_LENGTH",
    "GlobError",
    "GlobRule",
    "TraversalError",
    "glob_match",
    "match_paths",
    "parse_rule",
    "select_paths",
    "validate_path",
    "validate_pattern",
]

MAX_TEXT_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

_GLOBSTAR = "**"
_ESCAPE = "\\"


class GlobError(ValueError):
    """Raised when a pattern, path, rule or argument is malformed."""


class TraversalError(GlobError):
    """Raised when a pattern or path is absolute or contains a ``..`` segment."""


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that either selects (``negated=False``) or excludes paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if type(self.negated) is not bool:
            raise GlobError("rule 'negated' must be a bool")


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise GlobError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if len(value) > MAX_TEXT_LENGTH:
        raise GlobError(f"{what} exceeds {MAX_TEXT_LENGTH} characters")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL characters")
    return value


def _check_segments(value: str, what: str) -> None:
    if value.startswith("/"):
        raise TraversalError(f"{what} must be relative, not absolute")
    for segment in value.split("/"):
        if segment == "..":
            raise TraversalError(f"{what} must not contain '..' segments")
        if segment == "":
            raise GlobError(f"{what} must not contain empty segments")
        if segment == ".":
            raise GlobError(f"{what} must not contain '.' segments")


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob pattern, else raise ``GlobError``."""
    text = _check_text(pattern, "pattern")
    _check_segments(text, "pattern")
    for segment in text.split("/"):
        if segment == _GLOBSTAR:
            continue
        if _GLOBSTAR in segment:
            raise GlobError("'**' must be a whole path segment")
        _compile_segment(segment)
    return text


def validate_path(path: object) -> str:
    """Return ``path`` if it is a well-formed relative path, else raise ``GlobError``."""
    text = _check_text(path, "path")
    _check_segments(text, "path")
    return text


def parse_rule(text: object) -> GlobRule:
    """Parse ``'!pattern'`` into a negated rule, or ``'pattern'`` into a selecting rule."""
    raw = _check_text(text, "rule")
    if raw.startswith("!"):
        return GlobRule(raw[1:], negated=True)
    return GlobRule(raw, negated=False)


# --- segment compilation -------------------------------------------------

# Token kinds: ("lit", char), ("any",), ("star",), ("set", negated, ranges)
_Token = tuple


@lru_cache(maxsize=1024)
def _compile_segment(segment: str) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    i = 0
    n = len(segment)
    while i < n:
        c = segment[i]
        if c == _ESCAPE:
            if i + 1 >= n:
                raise GlobError("dangling escape character in pattern")
            tokens.append(("lit", segment[i + 1]))
            i += 2
        elif c == "*":
            if segment[i : i + 2] == _GLOBSTAR:
                raise GlobError("'**' must be a whole path segment")
            tokens.append(("star",))
            i += 1
        elif c == "?":
            tokens.append(("any",))
            i += 1
        elif c == "[":
            token, i = _parse_set(segment, i)
            tokens.append(token)
        else:
            tokens.append(("lit", c))
            i += 1
    return tuple(tokens)


def _parse_set(segment: str, start: int) -> tuple[_Token, int]:
    n = len(segment)
    i = start + 1
    negated = False
    if i < n and segment[i] in "!^":
        negated = True
        i += 1
    ranges: list[tuple[str, str]] = []
    first = True
    while True:
        if i >= n:
            raise GlobError("unclosed '[' in pattern")
        c = segment[i]
        if c == "]" and not first:
            i += 1
            break
        if c == _ESCAPE:
            i += 1
            if i >= n:
                raise GlobError("dangling escape character in pattern")
            c = segment[i]
        i += 1
        hi = c
        if i + 1 < n and segment[i] == "-" and segment[i + 1] != "]":
            i += 1
            hi = segment[i]
            if hi == _ESCAPE:
                i += 1
                if i >= n:
                    raise GlobError("dangling escape character in pattern")
                hi = segment[i]
            i += 1
            if hi < c:
                raise GlobError("reversed range in bracket expression")
        ranges.append((c, hi))
        first = False
    if not ranges:
        raise GlobError("empty bracket expression")
    return ("set", negated, tuple(ranges)), i


def _token_matches(token: _Token, char: str) -> bool:
    kind = token[0]
    if kind == "lit":
        return char == token[1]
    if kind == "any":
        return True
    # kind == "set"
    _, negated, ranges = token
    inside = any(lo <= char <= hi for lo, hi in ranges)
    return inside != negated


def _segment_matches(tokens: tuple[_Token, ...], name: str) -> bool:
    if not name:
        return False
    # A wildcard never matches a leading period unless the pattern says so.
    if name[0] == "." and not (tokens and tokens[0] == ("lit", ".")):
        return False
    states = {0}
    for token in tokens:
        nxt: set[int] = set()
        for pos in states:
            if token[0] == "star":
                nxt.update(range(pos, len(name) + 1))
            elif pos < len(name) and _token_matches(token, name[pos]):
                nxt.add(pos + 1)
        states = nxt
        if not states:
            return False
    return len(name) in states


def _is_hidden(name: str) -> bool:
    return name.startswith(".")


def _match_segments(pattern_segments: list[str], path_segments: list[str]) -> bool:
    """Match whole segment lists iteratively (no recursion, bounded by input size)."""
    count = len(path_segments)
    states = {0}
    for segment in pattern_segments:
        nxt: set[int] = set()
        if segment == _GLOBSTAR:
            for pos in states:
                k = pos
                while True:
                    nxt.add(k)
                    if k >= count or _is_hidden(path_segments[k]):
                        break
                    k += 1
        else:
            tokens = _compile_segment(segment)
            for pos in states:
                if pos < count and _segment_matches(tokens, path_segments[pos]):
                    nxt.add(pos + 1)
        states = nxt
        if not states:
            return False
    return count in states


# --- public matching API -------------------------------------------------


def glob_match(pattern: str, path: str) -> bool:
    """Return True if ``path`` matches ``pattern`` (both validated)."""
    pat = validate_pattern(pattern)
    target = validate_path(path)
    return _match_segments(pat.split("/"), target.split("/"))


def match_paths(pattern: str, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths that match ``pattern``."""
    pat = validate_pattern(pattern)
    segments = pat.split("/")
    matched = {
        target
        for target in _validated_paths(paths)
        if _match_segments(segments, target.split("/"))
    }
    return tuple(sorted(matched))


def select_paths(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> tuple[str, ...]:
    """Apply ordered include/exclude rules to ``paths``.

    A path is selected when the last rule matching it is a non-negated rule.
    Paths matched by no rule are not selected.  Returns a sorted, de-duplicated
    tuple.
    """
    compiled: list[tuple[list[str], bool]] = []
    for rule in _rules(rules):
        compiled.append((rule.pattern.split("/"), rule.negated))
    selected: set[str] = set()
    for target in _validated_paths(paths):
        segments = target.split("/")
        verdict = False
        for pattern_segments, negated in compiled:
            if _match_segments(pattern_segments, segments):
                verdict = not negated
        if verdict:
            selected.add(target)
    return tuple(sorted(selected))


def _validated_paths(paths: object) -> list[str]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise GlobError("paths must be an iterable of str, not a single value")
    return [validate_path(item) for item in paths]


def _rules(rules: object) -> list[GlobRule]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise GlobError("rules must be an iterable of str or GlobRule")
    result: list[GlobRule] = []
    for item in rules:
        if type(item) is GlobRule:
            result.append(item)
        elif type(item) is str:
            result.append(parse_rule(item))
        else:
            raise GlobError(
                f"rule must be a str or GlobRule, not {type(item).__name__}"
            )
    return result
