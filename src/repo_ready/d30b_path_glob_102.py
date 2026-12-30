"""POSIX-style glob matching over relative paths (variant d30b-102).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment (never ``/``);
* ``?`` matches exactly one character within a segment;
* ``[...]`` matches one character from a class, with ``a-z`` ranges and a
  leading ``!`` or ``^`` for negation (``]`` is literal when first);
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``;
* a segment that is exactly ``**`` matches zero or more whole segments.

A :class:`GlobRule` prefixed with ``!`` is a negation rule.  :func:`select_paths`
applies rules in order and the last rule that matches a path decides whether it
is selected, like ``.gitignore``.  Results are de-duplicated and sorted by code
point, so they never depend on input order.

Both patterns and paths must be relative POSIX paths without empty, ``.`` or
``..`` segments; anything else (including control characters and absolute
paths) raises :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TypeVar

_T = TypeVar("_T")
_RECURSIVE = "**"
_NEGATION = "!"
_FORBIDDEN_SEGMENTS = frozenset({"", "."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path.

    Raises :class:`GlobError` for non-strings, empty strings, control
    characters, absolute paths, trailing slashes and empty, ``.`` or ``..``
    segments (traversal).
    """
    _check_relative(path, "path")
    return path


def _check_relative(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    for segment in value.split("/"):
        if segment == "..":
            raise GlobError(f"{label} must not contain '..' traversal: {value!r}")
        if segment in _FORBIDDEN_SEGMENTS:
            raise GlobError(f"{label} must not contain empty or '.' segments: {value!r}")


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False
    _segments: tuple[re.Pattern[str] | None, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        _check_relative(self.pattern, "pattern")
        segments = tuple(
            None if segment == _RECURSIVE else _compile_segment(segment, self.pattern)
            for segment in self.pattern.split("/")
        )
        object.__setattr__(self, "_segments", segments)

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``; a leading ``!`` makes it a negation rule."""
        if not isinstance(text, str):
            raise GlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION):], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern (ignoring negation)."""
        parts = validate_path(path).split("/")
        count = len(parts)
        # Indices into ``parts`` reachable after consuming the segments so far.
        reachable = {0}
        for segment in self._segments:
            if segment is None:
                reachable = set(range(min(reachable), count + 1))
            else:
                reachable = {
                    index + 1
                    for index in reachable
                    if index < count and segment.fullmatch(parts[index])
                }
            if not reachable:
                return False
        return count in reachable


def _compile_segment(segment: str, pattern: str) -> re.Pattern[str]:
    if _RECURSIVE in segment:
        raise GlobError(f"'**' must be a whole segment: {pattern!r}")
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            out.append(".*")
        elif char == "?":
            out.append(".")
        elif char == "[":
            regex, index = _compile_class(segment, index, pattern)
            out.append(regex)
            continue
        elif char == "\\":
            index += 1
            if index == len(segment):
                raise GlobError(f"pattern has a dangling escape: {pattern!r}")
            out.append(re.escape(segment[index]))
        else:
            out.append(re.escape(char))
        index += 1
    return re.compile("".join(out), re.DOTALL)


def _compile_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` class at ``start``; return regex and next index."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    members: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        first = False
        low = segment[index]
        if low == "\\":
            index += 1
            if index == len(segment):
                break
            low = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high = segment[index + 1]
            index += 2
            if high == "\\":
                if index == len(segment):
                    break
                high = segment[index]
                index += 1
            if high < low:
                raise GlobError(f"pattern has a reversed range {low}-{high}: {pattern!r}")
            members.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            members.append(re.escape(low))
    if index >= len(segment):
        raise GlobError(f"pattern has an unterminated '[': {pattern!r}")
    return f"[{'^' if negate else ''}{''.join(members)}]", index + 1


def _as_sequence(values: Iterable[_T], label: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{label} must be an iterable of strings, not {type(values).__name__}")
    return tuple(values)


def parse_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse rule strings (or pass through :class:`GlobRule` objects) in order."""
    return tuple(
        rule if isinstance(rule, GlobRule) else GlobRule.parse(rule)
        for rule in _as_sequence(rules, "rules")
    )


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the non-negated glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def select_paths(
    rules: Iterable[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    The last rule matching a path decides: a plain rule selects it, a negation
    rule deselects it.  Paths matching no rule are not selected.  Every path is
    validated, even when no rules are given.
    """
    compiled = parse_rules(rules)
    candidates = {validate_path(path) for path in _as_sequence(paths, "paths")}
    selected = []
    for path in candidates:
        verdict = False
        for rule in compiled:
            if rule.matches(path):
                verdict = not rule.negated
        if verdict:
            selected.append(path)
    return tuple(sorted(selected))
