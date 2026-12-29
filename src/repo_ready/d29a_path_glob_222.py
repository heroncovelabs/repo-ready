"""POSIX-style glob matching for repository-relative paths (variant d29a-222).

Paths are ``/``-separated and relative to the repository root.  Matching is
done one segment at a time:

* ``*``, ``?`` and ``[...]`` (including ``[!...]`` and ``[^...]``) never cross
  a ``/``.
* A segment that is exactly ``**`` matches zero or more path segments.  A
  ``**`` embedded in a longer segment is malformed and rejected.
* A leading ``.`` must be matched by an explicit ``.`` in the pattern (POSIX
  pathname expansion rule).  ``**`` does not descend into hidden segments.
* ``a/**`` matches ``a`` itself as well as anything below it.

Rules may be negated with a leading ``!``.  :func:`filter_paths` applies the
rules in order and the last rule that matches a path decides whether it is
kept, so ``["src/**", "!src/gen/**"]`` keeps everything under ``src`` except
``src/gen``.  A path matched by no rule is not kept.

Malformed patterns and paths (wrong type, empty segments, ``.``/``..``
segments, absolute paths, backslashes, control characters, unbalanced
brackets) raise :class:`PathGlobError`.  Results are returned as sorted,
de-duplicated tuples so the output does not depend on input order.

This module uses only the standard library.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobRule",
    "PathGlobError",
    "compile_rules",
    "filter_paths",
    "match_path",
    "parse_rule",
]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\\")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A parsed glob pattern.

    ``pattern`` is the body without the leading ``!``; ``negated`` records
    whether the rule excludes matching paths.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _check_pattern_body(self.pattern)
        if type(self.negated) is not bool:
            raise PathGlobError(
                f"negated must be a bool, got {type(self.negated).__name__}"
            )

    def matches(self, path: str) -> bool:
        """Return whether this rule's pattern matches ``path``."""
        return _matches(self.pattern.split(_SEPARATOR), _split_path(path))


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a str, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PathGlobError(f"{what} is not valid Unicode text") from exc
    for char in value:
        if ord(char) < 0x20 or ord(char) == 0x7F:
            raise PathGlobError(f"{what} contains a control character: {char!r}")
    if any(char in _FORBIDDEN_CHARS for char in value):
        raise PathGlobError(f"{what} contains a backslash: {value!r}")
    return value


def _check_brackets(segment: str) -> None:
    i = 0
    n = len(segment)
    while i < n:
        if segment[i] != "[":
            i += 1
            continue
        j = i + 1
        if j < n and segment[j] in "!^":
            j += 1
        if j < n and segment[j] == "]":
            j += 1  # a leading ']' is a literal member of the class
        close = segment.find("]", j)
        if close < 0:
            raise PathGlobError(f"unbalanced '[' in pattern segment {segment!r}")
        i = close + 1


def _check_pattern_body(body: object) -> None:
    text = _check_text(body, "pattern")
    if not text:
        raise PathGlobError("pattern must be a non-empty string")
    if text.startswith(_SEPARATOR) or text.endswith(_SEPARATOR):
        raise PathGlobError(f"pattern must be relative and not end with '/': {text!r}")
    for segment in text.split(_SEPARATOR):
        if segment in ("", ".", ".."):
            raise PathGlobError(f"pattern has an invalid segment {segment!r}: {text!r}")
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole segment: {text!r}")
        if segment != _RECURSIVE:
            _check_brackets(segment)


def _split_path(path: object) -> list[str]:
    text = _check_text(path, "path")
    if not text:
        raise PathGlobError("path must be a non-empty string")
    if text.startswith(_SEPARATOR) or text.endswith(_SEPARATOR):
        raise PathGlobError(f"path must be relative and not end with '/': {text!r}")
    segments = text.split(_SEPARATOR)
    for segment in segments:
        if segment in ("", ".", ".."):
            raise PathGlobError(f"path has an invalid segment {segment!r}: {text!r}")
    return segments


def _translate_segment(pattern_segment: str) -> str:
    """Rewrite ``[^...]`` to the ``[!...]`` form understood by fnmatch."""
    return pattern_segment.replace("[^", "[!")


def _segment_matches(pattern_segment: str, segment: str) -> bool:
    if segment.startswith(".") and not pattern_segment.startswith("."):
        return False
    return fnmatchcase(segment, _translate_segment(pattern_segment))


def _close_over_recursive(pattern: list[str], states: set[int]) -> set[int]:
    """Add states reached by letting each ``**`` match zero segments."""
    closed = set(states)
    # Indices only grow, so one ordered pass reaches the full closure.
    for index in range(len(pattern)):
        if index in closed and pattern[index] == _RECURSIVE:
            closed.add(index + 1)
    return closed


def _matches(pattern: list[str], segments: list[str]) -> bool:
    """Set-based NFA simulation of segment matching; no recursion depth issues."""
    accept = len(pattern)
    states = _close_over_recursive(pattern, {0})
    for segment in segments:
        advanced: set[int] = set()
        for index in states:
            if index >= accept:
                continue
            if pattern[index] == _RECURSIVE:
                if not segment.startswith("."):
                    advanced.add(index)  # '**' swallows this segment
            elif _segment_matches(pattern[index], segment):
                advanced.add(index + 1)
        states = _close_over_recursive(pattern, advanced)
        if not states:
            return False
    return accept in states


def parse_rule(text: object) -> GlobRule:
    """Parse ``text`` (optionally prefixed with ``!``) into a :class:`GlobRule`."""
    raw = _check_text(text, "rule")
    negated = raw.startswith(_NEGATION)
    body = raw[1:] if negated else raw
    return GlobRule(pattern=body, negated=negated)


def compile_rules(patterns: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse an ordered iterable of patterns (or rules) into a tuple of rules."""
    rules: list[GlobRule] = []
    for item in _iterate(patterns, "patterns"):
        if isinstance(item, GlobRule):
            rules.append(item)
        else:
            rules.append(parse_rule(item))
    return tuple(rules)


def match_path(pattern: object, path: object) -> bool:
    """Return whether the non-negated ``pattern`` matches ``path``.

    A pattern starting with ``!`` is rejected; use :func:`filter_paths` for
    negation rules.
    """
    rule = parse_rule(pattern)
    if rule.negated:
        raise PathGlobError("match_path does not accept negated patterns; use filter_paths")
    return rule.matches(path)  # type: ignore[arg-type]


def filter_paths(
    patterns: Iterable[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` kept by the ordered ``patterns``.

    Each path is kept when the last rule matching it is a positive rule.
    Every path is validated, even when no rule is given.
    """
    rules = compile_rules(patterns)
    kept: set[str] = set()
    for path in _iterate(paths, "paths"):
        segments = _split_path(path)
        decision = False
        for rule in rules:
            if _matches(rule.pattern.split(_SEPARATOR), segments):
                decision = not rule.negated
        if decision:
            kept.add(path)
    return tuple(sorted(kept))


def _iterate(values: object, what: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{what} must be an iterable of strings, not {type(values).__name__}")
    return values
