"""POSIX glob matching for relative repository paths (variant d28f-022).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches exactly
  one character, and ``[...]`` matches one character from a set (``[!...]`` or
  ``[^...]`` negates it, ``a-z`` is a range, a leading ``]`` is literal).
* A segment that is exactly ``**`` matches zero or more whole segments, so
  ``src/**/*.py`` matches ``src/a.py`` and ``src/x/y/a.py``.
* Outside brackets a backslash makes the next character literal.

:func:`select_paths` applies an ordered list of rules where a leading ``!``
negates a rule; the last rule that matches a path decides whether it is
selected.  Results are de-duplicated and sorted by path segments, so the output
does not depend on input order.

Paths and patterns must be relative POSIX paths without empty, ``.`` or ``..``
segments; anything else raises :class:`PathGlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rule lists."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile_pattern(_check_text(self.pattern, "pattern"))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return _match_segments(_compile_pattern(self.pattern), _split_path(path))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a rule; a single leading ``!`` marks it negated."""
    text = _check_text(text, "rule")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def select_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    String rules are parsed with :func:`parse_rule`.  A path is selected when
    the last rule matching it is not negated; paths matching no rule are
    dropped, so an empty rule list selects nothing.
    """
    parsed = tuple(_coerce_rule(rule) for rule in _check_iterable(rules, "rules"))
    unique = {_check_path(path) for path in _check_iterable(paths, "paths")}
    selected = [path for path in unique if _is_selected(parsed, path)]
    return tuple(sorted(selected, key=_sort_key))


def _is_selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    for rule in reversed(rules):
        if rule.matches(path):
            return not rule.negated
    return False


def _coerce_rule(rule: object) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise PathGlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")


def _check_iterable(values: object, name: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{name} must be an iterable of values, not {type(values).__name__}")
    return values


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{name} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{name} must be a non-empty string")
    if "\x00" in value:
        raise PathGlobError(f"{name} must not contain NUL characters")
    return value


def _split_segments(value: str, name: str) -> tuple[str, ...]:
    if value.startswith("/"):
        raise PathGlobError(f"{name} must be relative: {value!r}")
    segments = tuple(value.split("/"))
    if "" in segments:
        raise PathGlobError(f"{name} must not contain empty segments: {value!r}")
    if ".." in segments:
        raise PathGlobError(f"{name} must not traverse upward with '..': {value!r}")
    if "." in segments:
        raise PathGlobError(f"{name} must not contain '.' segments: {value!r}")
    return segments


def _split_path(path: object) -> tuple[str, ...]:
    return _split_segments(_check_text(path, "path"), "path")


def _check_path(path: object) -> str:
    return "/".join(_split_path(path))


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


# A compiled pattern is a tuple of per-segment regexes, with None for ``**``.
_CompiledPattern = tuple[re.Pattern[str] | None, ...]


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> _CompiledPattern:
    return tuple(
        None if segment == _RECURSIVE else _translate_segment(segment)
        for segment in _split_segments(pattern, "pattern")
    )


def _translate_segment(segment: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_RECURSIVE, index):
                raise PathGlobError(f"'**' must be a whole path segment: {segment!r}")
            parts.append(".*")
            index += 1
        elif char == "?":
            parts.append(".")
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index + 1)
            parts.append(bracket)
        elif char == "\\":
            if index + 1 == len(segment):
                raise PathGlobError(f"pattern segment ends with a backslash: {segment!r}")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    return re.compile("".join(parts), re.DOTALL)


def _translate_bracket(segment: str, index: int) -> tuple[str, int]:
    """Translate the bracket expression opening before ``index``; return the end index."""
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise PathGlobError(f"unterminated '[' in pattern segment: {segment!r}")
        char = segment[index]
        if char == "]" and items:
            break
        if index + 2 < len(segment) and segment[index + 1] == "-" and segment[index + 2] != "]":
            low, high = char, segment[index + 2]
            if low > high:
                raise PathGlobError(f"invalid range {low}-{high} in pattern segment: {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 3
        else:
            items.append(re.escape(char))
            index += 1
    return "[" + ("^" if negate else "") + "".join(items) + "]", index + 1


def _match_segments(pattern: _CompiledPattern, parts: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match(p: int, s: int) -> bool:
        if p == len(pattern):
            return s == len(parts)
        regex = pattern[p]
        if regex is None:
            return any(match(p + 1, k) for k in range(s, len(parts) + 1))
        return s < len(parts) and regex.fullmatch(parts[s]) is not None and match(p + 1, s + 1)

    return match(0, 0)
