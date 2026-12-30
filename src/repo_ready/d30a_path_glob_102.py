"""POSIX glob matching for relative repository paths (variant d30a-102).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters and ``?`` exactly one character,
  neither ever crossing ``/``;
* ``[...]`` is a bracket expression with ranges (``[a-z]``), negation
  (``[!a]`` or ``[^a]``) and a literal ``]`` when it comes first (``[]a]``);
* ``\\`` escapes the next character;
* a segment that is exactly ``**`` matches zero or more whole segments, so
  ``a/**/b`` matches ``a/b`` and ``a/x/y/b``.  ``**`` anywhere else is an
  error.

Dot-files are matched like any other name.  Paths and patterns must be
relative POSIX paths without empty, ``.`` or ``..`` segments; anything else,
including traversal attempts, raises :class:`GlobError`.

A :class:`RuleSet` applies an ordered list of rules where a leading ``!``
negates a rule and the last matching rule decides whether a path is
included.  :func:`filter_paths` returns the included paths de-duplicated and
sorted segment by segment, so results never depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_LENGTH = 4096
_RECURSIVE = "**"
_NEGATION = "!"
_ESCAPED_CHAR = re.compile(r"\\(.)", re.DOTALL)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules exclude what they match."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether the validated ``path`` matches the pattern."""
        return self._regex.fullmatch(validate_path(path)) is not None


@dataclass(frozen=True)
class RuleSet:
    """Ordered rules where the last rule matching a path decides inclusion."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.rules, (str, bytes)):
            raise GlobError("rules must be a sequence of GlobRule")
        try:
            rules = tuple(self.rules)
        except TypeError:
            raise GlobError("rules must be a sequence of GlobRule") from None
        for rule in rules:
            if not isinstance(rule, GlobRule):
                raise GlobError(f"rules must contain only GlobRule, got {type(rule).__name__}")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_patterns(cls, patterns: Iterable[str]) -> RuleSet:
        """Build a rule set from rule strings such as ``"src/**"`` or ``"!*.pyc"``."""
        if isinstance(patterns, (str, bytes)):
            raise GlobError("patterns must be an iterable of strings, not a single string")
        try:
            items = tuple(patterns)
        except TypeError:
            raise GlobError("patterns must be an iterable of strings") from None
        return cls(tuple(parse_rule(item) for item in items))

    def is_included(self, path: str) -> bool:
        """Return whether ``path`` is selected; unmatched paths are excluded."""
        path = validate_path(path)
        included = False
        for rule in self.rules:
            if rule._regex.fullmatch(path) is not None:
                included = not rule.negated
        return included

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the included paths, de-duplicated and deterministically sorted."""
        if isinstance(paths, (str, bytes)):
            raise GlobError("paths must be an iterable of strings, not a single string")
        try:
            items = tuple(paths)
        except TypeError:
            raise GlobError("paths must be an iterable of strings") from None
        return sort_paths(path for path in items if self.is_included(path))


def parse_rule(text: str) -> GlobRule:
    """Parse a rule string; a leading ``!`` negates it.

    ``\\!`` is a literal ``!``; an unescaped ``!!`` prefix is rejected.
    """
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith(_NEGATION * 2):
        raise GlobError(f"double negation is ambiguous, escape a literal '!': {text!r}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def filter_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Apply the rule strings ``patterns`` to ``paths`` and return sorted matches."""
    return RuleSet.from_patterns(patterns).filter(paths)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Sort validated paths segment by segment, so ``a/b`` precedes ``a-b``."""
    return tuple(sorted({validate_path(path) for path in paths}, key=lambda p: p.split("/")))


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path."""
    _check_text(path, "path")
    if "\\" in path:
        raise GlobError(f"path must use '/' separators: {path!r}")
    _check_segments(path, path.split("/"), "path")
    return path


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a glob ``pattern`` into a regex for use with ``fullmatch``."""
    _check_text(pattern, "pattern")
    segments = pattern.split("/")
    _check_segments(pattern, [_ESCAPED_CHAR.sub(r"\1", s) for s in segments], "pattern")
    collapsed: list[str] = []
    for segment in segments:
        if not (segment == _RECURSIVE and collapsed and collapsed[-1] == _RECURSIVE):
            collapsed.append(segment)
    if collapsed == [_RECURSIVE]:
        return re.compile(r"[^/]+(?:/[^/]+)*")
    parts: list[str] = []
    last = len(collapsed) - 1
    for index, segment in enumerate(collapsed):
        if segment == _RECURSIVE:
            if index == 0:
                parts.append(r"(?:[^/]+/)*")
            elif index == last:
                parts.append(r"(?:/[^/]+)*")
            else:
                parts.append(r"(?:/[^/]+)*/")
            continue
        if index > 0 and collapsed[index - 1] != _RECURSIVE:
            parts.append("/")
        parts.append(_translate_segment(segment, pattern))
    return re.compile("".join(parts))


def _check_text(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if len(value) > MAX_LENGTH:
        raise GlobError(f"{label} exceeds {MAX_LENGTH} characters")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} must not contain control characters: {value!r}")


def _check_segments(value: str, segments: list[str], label: str) -> None:
    if value.startswith("/"):
        raise GlobError(f"{label} must be relative: {value!r}")
    for segment in segments:
        if not segment:
            raise GlobError(f"{label} must not contain empty segments: {value!r}")
        if segment == "..":
            raise GlobError(f"{label} must not traverse with '..': {value!r}")
        if segment == ".":
            raise GlobError(f"{label} must not contain '.' segments: {value!r}")


def _translate_segment(segment: str, pattern: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            literal, index = _read_escaped(segment, index, pattern)
            parts.append(re.escape(literal))
        elif char == "*":
            if segment.startswith("*", index + 1):
                raise GlobError(f"'**' must be a whole path segment: {pattern!r}")
            parts.append(r"[^/]*")
            index += 1
        elif char == "?":
            parts.append(r"[^/]")
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index, pattern)
            parts.append(bracket)
        else:
            parts.append(re.escape(char))
            index += 1
    return "".join(parts)


def _read_escaped(segment: str, index: int, pattern: str) -> tuple[str, int]:
    if index + 1 >= len(segment):
        raise GlobError(f"dangling escape in pattern: {pattern!r}")
    return segment[index + 1], index + 2


def _read_bracket_char(segment: str, index: int, pattern: str) -> tuple[str, int]:
    char = segment[index]
    if char == "\\":
        return _read_escaped(segment, index, pattern)
    if char == "[" and segment[index + 1 : index + 2] in (":", "=", "."):
        raise GlobError(f"bracket classes like '[:alpha:]' are not supported: {pattern!r}")
    return char, index + 1


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    index = start + 1
    negated = segment[index : index + 1] in ("!", "^")
    if negated:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise GlobError(f"unclosed '[' in pattern: {pattern!r}")
        if segment[index] == "]" and items:
            break
        low, index = _read_bracket_char(segment, index, pattern)
        if segment.startswith("-", index) and segment[index + 1 : index + 2] not in ("", "]"):
            high, index = _read_bracket_char(segment, index + 1, pattern)
            if high < low:
                raise GlobError(f"reversed range '{low}-{high}' in pattern: {pattern!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    body = "".join(items)
    return (f"[^/{body}]" if negated else f"[{body}]"), index + 1
