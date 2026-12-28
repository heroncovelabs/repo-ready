"""POSIX-style glob matching for repository-relative paths (variant d28f-152).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` matches one;
* ``[abc]``, ``[a-z]`` and ``[!abc]`` / ``[^abc]`` are bracket expressions,
  where a ``]`` placed first is literal;
* ``\\x`` matches the character ``x`` literally;
* a segment that is exactly ``**`` matches zero or more whole segments.

As in POSIX shells, a segment starting with ``.`` is hidden: it is matched
only by a pattern segment that starts with a literal ``.``, never by a
wildcard or by ``**``.

:func:`filter_paths` applies an ordered list of rules where a leading ``!``
negates a rule; the last rule matching a path decides whether it is kept.
Paths and patterns must be relative POSIX paths: absolute paths, backslashes,
NUL bytes and ``..`` traversal segments are rejected with
:class:`PathGlobError`.  Results are de-duplicated and sorted by segment so
output is deterministic regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rule lists."""


@dataclass(frozen=True)
class _Segment:
    """One compiled pattern segment; ``regex`` is ``None`` for ``**``."""

    regex: re.Pattern[str] | None
    literal_dot: bool = False

    def matches(self, name: str) -> bool:
        if self.regex is None:
            return not name.startswith(".")
        if name.startswith(".") and not self.literal_dot:
            return False
        return self.regex.fullmatch(name) is not None


def _split(value: object, kind: str) -> tuple[str, ...]:
    """Validate ``value`` as a relative POSIX path and return its segments."""
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathGlobError(f"{kind} must be a non-empty string")
    if "\0" in value:
        raise PathGlobError(f"{kind} must not contain NUL bytes: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    if kind == "path" and "\\" in value:
        raise PathGlobError(f"path must use '/' separators: {value!r}")
    segments = tuple(part for part in value.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathGlobError(f"{kind} must not traverse upwards with '..': {value!r}")
    if not segments:
        raise PathGlobError(f"{kind} must name at least one segment: {value!r}")
    return segments


def _translate_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression opening at ``start``; return regex and end index."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        low = segment[index]
        if low == "\\" and index + 1 < len(segment):
            index += 1
            low = segment[index]
        index += 1
        first = False
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high = segment[index + 1]
            if high < low:
                raise PathGlobError(f"reversed range {low}-{high} in pattern segment {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 2
        else:
            items.append(re.escape(low))
    if index >= len(segment):
        raise PathGlobError(f"unterminated bracket expression in pattern segment {segment!r}")
    return f"[{'^' if negated else ''}{''.join(items)}]", index + 1


def _compile_segment(segment: str) -> _Segment:
    if segment == _RECURSIVE:
        return _Segment(regex=None)
    if _RECURSIVE in segment:
        raise PathGlobError(f"'**' must be a whole path segment: {segment!r}")
    parts: list[str] = []
    literal_dot = False
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            parts.append(".*")
            index += 1
        elif char == "?":
            parts.append(".")
            index += 1
        elif char == "[":
            regex, index = _translate_bracket(segment, index)
            parts.append(regex)
        else:
            if char == "\\":
                if index + 1 == len(segment):
                    raise PathGlobError(f"dangling escape in pattern segment {segment!r}")
                index += 1
                char = segment[index]
            literal_dot = literal_dot or (not parts and char == ".")
            parts.append(re.escape(char))
            index += 1
    return _Segment(regex=re.compile("".join(parts), re.DOTALL), literal_dot=literal_dot)


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules exclude the paths they match.

    ``pattern`` is normalized at construction (redundant ``/`` and ``.``
    segments removed); malformed patterns raise :class:`PathGlobError`.
    """

    pattern: str
    negated: bool = False
    _segments: tuple[_Segment, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        segments = _split(self.pattern, "pattern")
        object.__setattr__(self, "pattern", "/".join(segments))
        object.__setattr__(self, "_segments", tuple(_compile_segment(part) for part in segments))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``, treating one leading ``!`` as negation."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION):], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern (ignoring ``negated``)."""
        names = _split(path, "path")
        segments = self._segments

        @cache
        def match_from(seg: int, name: int) -> bool:
            if seg == len(segments):
                return name == len(names)
            if segments[seg].regex is None:
                if match_from(seg + 1, name):
                    return True
                return name < len(names) and segments[seg].matches(names[name]) and match_from(seg, name + 1)
            return name < len(names) and segments[seg].matches(names[name]) and match_from(seg + 1, name + 1)

        return match_from(0, 0)


def normalize_path(path: str) -> str:
    """Return ``path`` with redundant ``/`` and ``.`` segments removed."""
    return "/".join(_split(path, "path"))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Normalize, de-duplicate and sort ``paths`` segment by segment."""
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a single string")
    unique = {normalize_path(path) for path in paths}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def filter_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths kept by ``rules``.

    Rules are evaluated in order and the last one matching a path wins: a
    positive rule keeps it, a negated rule drops it.  Paths matched by no rule
    are dropped, so an empty rule list keeps nothing.
    """
    if isinstance(rules, str):
        raise PathGlobError("rules must be an iterable of patterns, not a single string")
    compiled: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            compiled.append(rule)
        elif isinstance(rule, str):
            compiled.append(GlobRule.parse(rule))
        else:
            raise PathGlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")
    return tuple(path for path in sort_paths(paths) if _is_kept(compiled, path))


def _is_kept(rules: list[GlobRule], path: str) -> bool:
    verdict = False
    for rule in rules:
        if rule.matches(path):
            verdict = not rule.negated
    return verdict
