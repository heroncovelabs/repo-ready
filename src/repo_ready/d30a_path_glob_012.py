"""POSIX-style glob matching for relative repository paths (variant d30a-012).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character, and ``[...]`` matches one character from a set.  A set may be
  negated with a leading ``!`` or ``^``, may contain ranges such as ``a-z``,
  and a ``]`` placed first is literal.  POSIX character classes
  (``[:alpha:]`` and friends) are not supported and are rejected.
* A segment that is exactly ``**`` matches zero or more whole segments.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* As in POSIX shells, a segment starting with ``.`` is only matched by a
  pattern segment that starts with a literal ``.``; ``**`` never descends
  into such hidden segments.

Paths and patterns must be relative POSIX paths without empty, ``.`` or
``..`` segments, so traversal outside the root is rejected up front.

:func:`select_paths` applies an ordered list of rules in the style of
``.gitignore``: a rule prefixed with ``!`` is a negation, and the last rule
matching a path decides whether it is selected.  Results are de-duplicated
and sorted segment by segment, so ``a/b`` sorts before ``a-b``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

MAX_PATH_LENGTH = 4096
MAX_PATTERN_LENGTH = 4096

_GLOBSTAR = "**"
_NEGATION = "!"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")
_ESCAPED_CHAR = re.compile(r"\\(.)")
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class _Segment:
    """One compiled pattern segment; ``regex`` is ``None`` for ``**``."""

    regex: re.Pattern[str] | None
    literal_dot: bool = False

    def matches(self, part: str) -> bool:
        if self.regex is None:
            return not part.startswith(".")
        if part.startswith(".") and not self.literal_dot:
            return False
        return self.regex.fullmatch(part) is not None


@dataclass(frozen=True)
class GlobPattern:
    """A validated, compiled glob pattern; build it with :func:`compile_pattern`."""

    source: str
    segments: tuple[_Segment, ...]

    def matches(self, path: str) -> bool:
        """Return whether the relative POSIX ``path`` matches this pattern."""
        parts = validate_path(path).split("/")
        count = len(self.segments)
        states = self._closure({0})
        for part in parts:
            advanced: set[int] = set()
            for index in states:
                if index == count:
                    continue
                segment = self.segments[index]
                if segment.matches(part):
                    advanced.add(index if segment.regex is None else index + 1)
            if not advanced:
                return False
            states = self._closure(advanced)
        return count in states

    def _closure(self, states: set[int]) -> set[int]:
        """Add the states reachable by letting ``**`` match zero segments."""
        result = set(states)
        pending = list(states)
        while pending:
            index = pending.pop()
            if index < len(self.segments) and self.segments[index].regex is None:
                if index + 1 not in result:
                    result.add(index + 1)
                    pending.append(index + 1)
        return result


@dataclass(frozen=True)
class GlobRule:
    """A pattern plus whether it re-excludes (``!``) previously selected paths."""

    pattern: GlobPattern
    negated: bool = False

    @property
    def source(self) -> str:
        return (_NEGATION if self.negated else "") + self.pattern.source


def _check_text(value: object, what: str, limit: int) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if len(value) > limit:
        raise PathGlobError(f"{what} exceeds {limit} characters")
    if _CONTROL_CHARS.search(value):
        raise PathGlobError(f"{what} {value!r} contains control characters")
    if value.startswith("/"):
        raise PathGlobError(f"{what} {value!r} must be relative, not absolute")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a clean relative POSIX path, else raise."""
    text = _check_text(path, "path", MAX_PATH_LENGTH)
    if "\\" in text:
        raise PathGlobError(f"path {text!r} must use '/' separators, not '\\'")
    for part in text.split("/"):
        if not part:
            raise PathGlobError(f"path {text!r} has an empty segment")
        if part in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"path {text!r} contains traversal segment {part!r}")
    return text


def _parse_bracket(segment: str, start: int, source: str) -> tuple[str, int]:
    """Translate the ``[...]`` set opening at ``start``; return (regex, next index)."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    chars: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise PathGlobError(f"pattern {source!r} has an unterminated '['")
        char = segment[index]
        if char == "]" and not first:
            break
        if char == "[" and segment[index + 1 : index + 2] in (":", ".", "="):
            raise PathGlobError(f"pattern {source!r} uses an unsupported bracket class")
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise PathGlobError(f"pattern {source!r} ends with a dangling '\\'")
            char = segment[index]
        index += 1
        first = False
        if segment[index : index + 1] == "-" and segment[index + 1 : index + 2] not in ("", "]"):
            end = segment[index + 1]
            index += 2
            if end == "\\":
                if index >= len(segment):
                    raise PathGlobError(f"pattern {source!r} ends with a dangling '\\'")
                end = segment[index]
                index += 1
            if end < char:
                raise PathGlobError(f"pattern {source!r} has a reversed range {char}-{end}")
            chars.append(f"{re.escape(char)}-{re.escape(end)}")
        else:
            chars.append(re.escape(char))
    return ("[^" if negate else "[") + "".join(chars) + "]", index + 1


def _compile_segment(segment: str, source: str) -> _Segment:
    if segment == _GLOBSTAR:
        return _Segment(regex=None)
    if _ESCAPED_CHAR.sub(r"\1", segment) in _TRAVERSAL_SEGMENTS:
        raise PathGlobError(f"pattern {source!r} contains traversal segment {segment!r}")
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment[index + 1 : index + 2] == "*":
                raise PathGlobError(f"pattern {source!r}: '**' must be a whole path segment")
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _parse_bracket(segment, index, source)
            parts.append(regex)
        elif char == "\\":
            if index + 1 >= len(segment):
                raise PathGlobError(f"pattern {source!r} ends with a dangling '\\'")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    literal_dot = segment.startswith(".") or segment.startswith("\\.")
    return _Segment(regex=re.compile("".join(parts)), literal_dot=literal_dot)


def compile_pattern(pattern: object) -> GlobPattern:
    """Validate and compile a glob ``pattern``; raise :class:`PathGlobError`."""
    text = _check_text(pattern, "pattern", MAX_PATTERN_LENGTH)
    segments: list[_Segment] = []
    for raw in text.split("/"):
        if not raw:
            raise PathGlobError(f"pattern {text!r} has an empty segment")
        segment = _compile_segment(raw, text)
        if segment.regex is None and segments and segments[-1].regex is None:
            continue  # "**/**" is equivalent to "**"
        segments.append(segment)
    return GlobPattern(source=text, segments=tuple(segments))


def parse_rule(rule: object) -> GlobRule:
    """Parse ``rule``; a single leading ``!`` marks it as a negation."""
    if isinstance(rule, GlobRule):
        return rule
    text = _check_text(rule, "rule", MAX_PATTERN_LENGTH + 1)
    negated = text.startswith(_NEGATION)
    if negated:
        text = text[1:]
        if text.startswith(_NEGATION):
            raise PathGlobError(f"rule {rule!r} has more than one '!'; escape a literal one as '\\!'")
    return GlobRule(pattern=compile_pattern(text), negated=negated)


def parse_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse an ordered sequence of rules, keeping their order."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise PathGlobError("rules must be an iterable of rule strings")
    return tuple(parse_rule(rule) for rule in rules)


def match_path(pattern: str | GlobPattern, path: str) -> bool:
    """Return whether ``path`` matches ``pattern``."""
    compiled = pattern if isinstance(pattern, GlobPattern) else compile_pattern(pattern)
    return compiled.matches(path)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, de-duplicate and sort ``paths`` segment by segment."""
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of path strings")
    unique = {validate_path(path) for path in paths}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def select_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted paths whose last matching rule is not a negation."""
    parsed = parse_rules(rules)
    selected: list[str] = []
    for path in sort_paths(paths):
        decision = False
        for rule in parsed:
            if rule.pattern.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)
