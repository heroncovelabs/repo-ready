"""POSIX glob matching for relative repository paths (variant d30b-062).

Patterns are matched against whole, ``/``-separated relative paths, one
segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character and ``[...]`` matches one character from a set (``[!...]``
  negates it, ``a-z`` is a range, a leading ``]`` is literal).
* A segment that is exactly ``**`` matches zero or more whole segments; as
  the final segment it matches one or more, so ``build/**`` selects
  everything below ``build`` but not ``build`` itself.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* As in POSIX pathname expansion, a leading ``.`` in a segment is never
  matched by a wildcard; the pattern segment must start with a literal dot.

A :class:`RuleSet` is an ordered list of rules where ``!pattern`` negates; the
last rule matching a path decides whether it is selected, and paths that no
rule matches are not selected.  Paths and patterns that are absolute, contain
``.``/``..`` segments, empty segments, backslashes or control characters are
rejected with :class:`GlobError`, so no input can escape the repository root.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_ANY_SEGMENT = r"(?!\.)[^/]+"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_segments(value: str, label: str) -> list[str]:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} must not contain control characters")
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    segments = value.split("/")
    if "" in segments:
        raise GlobError(f"{label} must not contain empty segments: {value!r}")
    if "." in segments or ".." in segments:
        raise GlobError(f"{label} must not contain '.' or '..' segments: {value!r}")
    return segments


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path."""
    _check_segments(path, "path")
    if "\\" in path:
        raise GlobError(f"path must use '/' separators: {path!r}")
    return path


def _path_sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opening at ``segment[start]``.

    Returns the regex character class and the index just past the closing
    ``]``.
    """
    i = start + 1
    negated = i < len(segment) and segment[i] == "!"
    if negated:
        i += 1
    chars: list[str] = []
    first = True
    while True:
        if i >= len(segment):
            raise GlobError(f"unterminated bracket expression in pattern {pattern!r}")
        char = segment[i]
        if char == "]" and not first:
            i += 1
            break
        if char == "[" and segment.startswith(("[:", "[=", "[."), i):
            raise GlobError(f"bracket classes are not supported in pattern {pattern!r}")
        if char == "\\":
            if i + 1 >= len(segment):
                raise GlobError(f"dangling escape in pattern {pattern!r}")
            i += 1
            char = segment[i]
        i += 1
        first = False
        if i + 1 < len(segment) and segment[i] == "-" and segment[i + 1] != "]":
            high = segment[i + 1]
            if high == "\\":
                if i + 2 >= len(segment):
                    raise GlobError(f"dangling escape in pattern {pattern!r}")
                high = segment[i + 2]
                i += 1
            if high < char:
                raise GlobError(f"reversed range {char}-{high} in pattern {pattern!r}")
            chars.append(f"{re.escape(char)}-{re.escape(high)}")
            i += 2
        else:
            chars.append(re.escape(char))
    body = "".join(chars)
    return (f"[^/{body}]" if negated else f"[{body}]"), i


def _translate_segment(segment: str, pattern: str) -> str:
    if _RECURSIVE in segment:
        raise GlobError(f"'**' must be a whole path segment in pattern {pattern!r}")
    parts: list[str] = []
    leading_dot = False
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "\\":
            if i + 1 >= len(segment):
                raise GlobError(f"dangling escape in pattern {pattern!r}")
            literal = segment[i + 1]
            leading_dot = leading_dot or (i == 0 and literal == ".")
            parts.append(re.escape(literal))
            i += 2
        elif char == "*":
            parts.append("[^/]*")
            i += 1
        elif char == "?":
            parts.append("[^/]")
            i += 1
        elif char == "[":
            translated, i = _translate_bracket(segment, i, pattern)
            parts.append(translated)
        else:
            leading_dot = leading_dot or (i == 0 and char == ".")
            parts.append(re.escape(char))
            i += 1
    prefix = "" if leading_dot else r"(?!\.)"
    return prefix + "".join(parts)


def _compile(pattern: str) -> re.Pattern[str]:
    segments = _check_segments(pattern, "pattern")
    if pattern.startswith(_NEGATION):
        raise GlobError(f"negation is only allowed in rules; escape a literal '!': {pattern!r}")
    collapsed: list[str] = []
    for segment in segments:
        if not (segment == _RECURSIVE and collapsed and collapsed[-1] == _RECURSIVE):
            collapsed.append(segment)
    parts: list[str] = []
    for index, segment in enumerate(collapsed):
        last = index == len(collapsed) - 1
        if segment == _RECURSIVE:
            parts.append(f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*" if last else f"(?:{_ANY_SEGMENT}/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + ("" if last else "/"))
    return re.compile("".join(parts))


@dataclass(frozen=True)
class GlobPattern:
    """A validated, compiled glob pattern."""

    source: str
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", _compile(self.source))

    def matches(self, path: str) -> bool:
        """Return whether the whole of ``path`` matches this pattern."""
        return self._regex.fullmatch(validate_path(path)) is not None


@dataclass(frozen=True)
class GlobRule:
    """One selection rule; ``negated`` rules deselect matching paths."""

    pattern: GlobPattern
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, GlobPattern):
            raise GlobError("rule pattern must be a GlobPattern")
        if not isinstance(self.negated, bool):
            raise GlobError("rule negated flag must be a bool")

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``pattern`` or ``!pattern`` into a rule."""
        if not isinstance(text, str):
            raise GlobError("rule must be a string")
        negated = text.startswith(_NEGATION)
        body = text[1:] if negated else text
        if negated and not body:
            raise GlobError("negated rule must have a pattern")
        if body != body.strip():
            raise GlobError(f"rule must not have surrounding whitespace: {text!r}")
        return cls(GlobPattern(body), negated)


@dataclass(frozen=True)
class RuleSet:
    """Ordered rules where the last matching rule decides selection."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rules, tuple) or not all(isinstance(r, GlobRule) for r in self.rules):
            raise GlobError("rules must be a tuple of GlobRule")

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> RuleSet:
        """Parse rule lines in order; errors name the offending index."""
        if isinstance(lines, str):
            raise GlobError("rules must be an iterable of strings, not a string")
        rules: list[GlobRule] = []
        for index, line in enumerate(lines):
            try:
                rules.append(GlobRule.parse(line))
            except GlobError as exc:
                raise GlobError(f"rule {index}: {exc}") from None
        return cls(tuple(rules))

    def selects(self, path: str) -> bool:
        """Return whether ``path`` is selected by the last matching rule."""
        validate_path(path)
        for rule in reversed(self.rules):
            if rule.pattern.matches(path):
                return not rule.negated
        return False

    def select(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected unique paths sorted segment by segment."""
        if isinstance(paths, str):
            raise GlobError("paths must be an iterable of strings, not a string")
        unique = {validate_path(path) for path in paths}
        return tuple(sorted((p for p in unique if self.selects(p)), key=_path_sort_key))


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return GlobPattern(pattern).matches(path)


def select_paths(rules: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return ``paths`` selected by the rule lines, sorted deterministically."""
    return RuleSet.from_lines(rules).select(paths)
