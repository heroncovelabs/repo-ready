"""POSIX-style path glob matching with ``**``, negation and strict validation.

A pattern is a relative POSIX path whose ``/``-separated segments may use
``*``, ``?`` and ``[...]`` (these never cross a ``/``).  A segment that is
exactly ``**`` matches zero or more whole path segments.  A pattern that
starts with ``!`` is a negation rule.

Rules are applied in order, gitignore-style: a path is selected when the
*last* rule matching it is a positive rule.  A negation therefore removes
paths selected by earlier rules, and a later positive rule can select them
again.  Results are de-duplicated and sorted by code point, so the output
depends only on the inputs.

Matching is segment-based and does not special-case dot files.  Absolute
paths, empty segments, ``.`` and ``..`` segments are rejected in both paths
and patterns, so traversal outside the base directory cannot be expressed.

The module uses only the standard library.  Every public function raises
:class:`PathGlobError` (a :class:`ValueError`) for any invalid argument or
record.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobRule",
    "PathGlobError",
    "compile_rules",
    "filter_paths",
    "glob_match",
    "normalize_path",
    "parse_rule",
]

NEGATION_PREFIX = "!"
RECURSIVE_SEGMENT = "**"
_ROOT_SEGMENTS = frozenset({"", ".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths, rules or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A single validated glob rule.

    ``pattern`` is the glob body without the ``!`` prefix and ``negated``
    records whether the rule removes matches.  Construction validates both
    fields, so instances are always well formed.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _validate_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True if this rule's pattern matches ``path``."""
        return glob_match(self.pattern, path)


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    return value


def _split_relative(value: str, what: str) -> tuple[str, ...]:
    if value.startswith("/"):
        raise PathGlobError(f"{what} must be relative, got {value!r}")
    segments = tuple(value.split("/"))
    for segment in segments:
        if segment in _ROOT_SEGMENTS:
            raise PathGlobError(f"{what} has an empty, '.' or '..' segment: {value!r}")
    return segments


def _validate_segment_brackets(segment: str, what: str) -> None:
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "[":
            close = index + 1
            if close < len(segment) and segment[close] in "!^":
                close += 1
            if close < len(segment) and segment[close] == "]":
                close += 1
            while close < len(segment) and segment[close] != "]":
                close += 1
            if close >= len(segment):
                raise PathGlobError(f"{what} has an unclosed '[' in segment {segment!r}")
            index = close + 1
            continue
        index += 1


def _validate_pattern(value: object) -> None:
    body = _check_text(value, "pattern")
    if body.startswith(NEGATION_PREFIX):
        raise PathGlobError("pattern body must not start with '!'; use negated=True")
    for segment in _split_relative(body, "pattern"):
        if segment == RECURSIVE_SEGMENT:
            continue
        if RECURSIVE_SEGMENT in segment:
            raise PathGlobError(f"'**' must be a whole segment, got {segment!r}")
        _validate_segment_brackets(segment, "pattern")


def normalize_path(path: object) -> str:
    """Validate a relative POSIX path and return it unchanged.

    Raises :class:`PathGlobError` for non-strings, empty strings, NUL
    characters, absolute paths, empty segments (``a//b`` or a trailing
    ``/``), and ``.`` or ``..`` segments.
    """
    text = _check_text(path, "path")
    _split_relative(text, "path")
    return text


def glob_match(pattern: object, path: object) -> bool:
    """Return True if ``pattern`` matches the whole of ``path``.

    ``pattern`` is a glob body without a ``!`` prefix; use :func:`parse_rule`
    to handle negation.  Both arguments are validated.
    """
    _validate_pattern(pattern)
    normalize_path(path)
    pattern_parts = tuple(pattern.split("/"))  # type: ignore[union-attr]
    path_parts = tuple(path.split("/"))  # type: ignore[union-attr]
    return _segments_match(pattern_parts, path_parts)


def _segments_match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    rows = len(pattern) + 1
    cols = len(path) + 1
    # reachable[i][j]: pattern[i:] can match path[j:].
    reachable = [[False] * cols for _ in range(rows)]
    reachable[len(pattern)][len(path)] = True
    for i in range(len(pattern) - 1, -1, -1):
        segment = pattern[i]
        for j in range(len(path), -1, -1):
            if segment == RECURSIVE_SEGMENT:
                # "**" consumes zero segments (next row) or one more segment.
                ok = reachable[i + 1][j] or (j < len(path) and reachable[i][j + 1])
            else:
                ok = j < len(path) and fnmatchcase(path[j], segment) and reachable[i + 1][j + 1]
            reachable[i][j] = ok
    return reachable[0][0]


def parse_rule(text: object) -> GlobRule:
    """Parse a rule string such as ``"src/**/*.py"`` or ``"!src/gen/**"``."""
    raw = _check_text(text, "rule")
    if raw.startswith(NEGATION_PREFIX):
        return GlobRule(pattern=raw[len(NEGATION_PREFIX):], negated=True)
    return GlobRule(pattern=raw, negated=False)


def compile_rules(patterns: object) -> tuple[GlobRule, ...]:
    """Turn a sequence of rule strings (or :class:`GlobRule` objects) into rules.

    ``patterns`` must be a list or tuple; a bare string is rejected because it
    would otherwise be iterated character by character.
    """
    if not isinstance(patterns, (list, tuple)):
        raise PathGlobError(f"patterns must be a list or tuple, not {type(patterns).__name__}")
    rules: list[GlobRule] = []
    for index, item in enumerate(patterns):
        if isinstance(item, GlobRule):
            rules.append(item)
        elif isinstance(item, str):
            rules.append(parse_rule(item))
        else:
            raise PathGlobError(f"patterns[{index}] must be a str or GlobRule, not {type(item).__name__}")
    return tuple(rules)


def _as_rules(rules: object) -> tuple[GlobRule, ...]:
    if isinstance(rules, GlobRule) or isinstance(rules, str):
        raise PathGlobError("rules must be a sequence, not a single rule or string")
    return compile_rules(rules)


def filter_paths(rules: Sequence[object], paths: Iterable[object]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``rules``.

    ``rules`` is a list or tuple of rule strings or :class:`GlobRule` objects.
    A path is selected when the last matching rule is positive; a path that no
    rule matches is not selected.  ``paths`` must be an iterable of strings
    (not a single string); every path is validated, even one that no rule
    matches.
    """
    compiled = _as_rules(rules)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of str, not a single string")
    selected: set[str] = set()
    for item in paths:
        path = normalize_path(item)
        verdict = False
        for rule in compiled:
            if rule.matches(path):
                verdict = not rule.negated
        if verdict:
            selected.add(path)
    return tuple(sorted(selected))
