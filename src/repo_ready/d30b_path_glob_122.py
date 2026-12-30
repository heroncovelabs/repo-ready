"""POSIX glob matching for relative repository paths (variant d30b-122).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters and ``?`` exactly one character;
* ``[abc]``, ``[a-z]`` and ``[!abc]`` are bracket expressions, where a ``]``
  directly after ``[`` or ``[!`` is literal;
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``;
* a segment that is exactly ``**`` matches zero or more whole segments.

Following POSIX, a segment starting with ``.`` is only matched by a pattern
segment that starts with a literal (or escaped) ``.``; wildcards (including ``**``) never
match a leading dot.

A rule is a pattern optionally prefixed with ``!`` to negate it.
:func:`filter_paths` applies rules in order and the last matching rule wins,
so ``["src/**", "!src/**/*.tmp"]`` selects everything under ``src`` except
temporary files.

Patterns and paths must be relative and normalized: absolute paths, empty
segments, ``.`` segments and ``..`` traversal are rejected with
:class:`GlobError`, as are control characters and backslashes in paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

MAX_LENGTH = 4096
_GLOBSTAR = "**"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobPattern:
    """A compiled rule; equality ignores the compiled segment matchers."""

    source: str
    negated: bool
    _segments: tuple[re.Pattern[str] | None, ...] = field(repr=False, compare=False)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return _match_segments(self._segments, validate_path(path).split("/"))


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if len(value) > MAX_LENGTH:
        raise GlobError(f"{label} exceeds {MAX_LENGTH} characters")
    if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in value):
        raise GlobError(f"{label} contains a control character")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    for segment in value.split("/"):
        if not segment:
            raise GlobError(f"{label} contains an empty segment: {value!r}")
        if segment == "..":
            raise GlobError(f"{label} contains '..' traversal: {value!r}")
        if segment == ".":
            raise GlobError(f"{label} contains a '.' segment: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    checked = _check_text(path, "path")
    if "\\" in checked:
        raise GlobError(f"path must use '/' separators: {checked!r}")
    return checked


def _parse_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]`` to a regex class."""
    index = start + 1
    negate = index < len(segment) and segment[index] == "!"
    if negate:
        index += 1
    items: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        low = segment[index]
        if index + 2 < len(segment) and segment[index + 1] == "-" and segment[index + 2] != "]":
            high = segment[index + 2]
            if low > high:
                raise GlobError(f"invalid range {low}-{high} in {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 3
        else:
            items.append(re.escape(low))
            index += 1
        first = False
    if index >= len(segment):
        raise GlobError(f"unterminated bracket expression in {segment!r}")
    return f"[{'^' if negate else ''}{''.join(items)}]", index + 1


def _compile_segment(segment: str) -> re.Pattern[str] | None:
    if segment == _GLOBSTAR:
        return None
    parts: list[str] = [] if segment.startswith((".", "\\.")) else [r"(?!\.)"]
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise GlobError(f"trailing escape in {segment!r}")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            if segment.startswith("*", index + 1):
                raise GlobError(f"'**' must be a whole segment: {segment!r}")
            parts.append(".*")
            index += 1
        elif char == "?":
            parts.append(".")
            index += 1
        elif char == "[":
            translated, index = _parse_bracket(segment, index)
            parts.append(translated)
        else:
            parts.append(re.escape(char))
            index += 1
    return re.compile("".join(parts), re.DOTALL)


def compile_pattern(rule: object) -> GlobPattern:
    """Compile a rule; a leading ``!`` marks it as negated."""
    if not isinstance(rule, str):
        raise GlobError(f"rule must be a string, got {type(rule).__name__}")
    negated = rule.startswith("!")
    source = _check_text(rule[1:] if negated else rule, "pattern")
    segments = tuple(_compile_segment(segment) for segment in source.split("/"))
    return GlobPattern(source, negated, segments)


def _advance_globstars(segments: Sequence[re.Pattern[str] | None], states: set[int]) -> set[int]:
    """Add the states reachable by letting ``**`` segments match nothing."""
    result = set(states)
    for state in states:
        while state < len(segments) and segments[state] is None:
            state += 1
            result.add(state)
    return result


def _match_segments(segments: Sequence[re.Pattern[str] | None], parts: Sequence[str]) -> bool:
    states = _advance_globstars(segments, {0})
    for part in parts:
        following: set[int] = set()
        for state in states:
            if state == len(segments):
                continue
            matcher = segments[state]
            if matcher is None:
                if not part.startswith("."):
                    following.add(state)
            elif matcher.fullmatch(part):
                following.add(state + 1)
        states = _advance_globstars(segments, following)
        if not states:
            return False
    return len(segments) in states


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) ``pattern``."""
    compiled = compile_pattern(pattern)
    if compiled.negated:
        raise GlobError("negation is only valid in a rule list")
    return compiled.matches(path)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """De-duplicate and sort paths segment by segment, so a directory's
    contents stay grouped (``a/b`` sorts before ``a.txt``)."""
    if isinstance(paths, str):
        raise GlobError("paths must be a collection of strings, not a string")
    checked = {validate_path(path) for path in paths}
    return tuple(sorted(checked, key=lambda path: path.split("/")))


def filter_paths(paths: Iterable[str], rules: Sequence[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules`` in deterministic order.

    A path is selected when the last rule matching it is not negated; paths
    matched by no rule are excluded.  Every path and rule is validated before
    any matching, so one malformed entry rejects the whole call.
    """
    if isinstance(paths, str) or isinstance(rules, str):
        raise GlobError("paths and rules must be collections of strings, not a string")
    compiled = [compile_pattern(rule) for rule in rules]
    checked = [validate_path(path) for path in paths]
    selected: list[str] = []
    for path in checked:
        parts = path.split("/")
        verdict = False
        for pattern in compiled:
            if _match_segments(pattern._segments, parts):
                verdict = not pattern.negated
        if verdict:
            selected.append(path)
    return sort_paths(selected)
