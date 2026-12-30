"""POSIX-style glob matching for repository paths (variant d30b-072).

Patterns and paths are relative POSIX paths split on ``/``.  Within a segment
``*`` matches any run of characters, ``?`` matches one character and
``[...]`` matches one character from a set (``[!...]`` or ``[^...]`` negates
it, ``a-z`` is a range, and a ``]`` placed first is literal).  None of them
ever match ``/``.  A backslash outside brackets makes the next character
literal.  As in POSIX ``glob``, a wildcard never matches a leading ``.`` of a
segment, so hidden names must be spelled out explicitly.

A segment that is exactly ``**`` matches zero or more whole segments; as the
final segment it matches one or more, i.e. everything below its parent.

A :class:`GlobMatcher` evaluates an ordered list of rules where a leading
``!`` negates a rule; the last rule that matches a path decides whether it is
selected.  Absolute paths, empty segments and ``.``/``..`` segments are
rejected in both patterns and paths, so a pattern can never reach outside the
tree it is applied to.  :func:`filter_paths` returns matches de-duplicated and
sorted segment by segment, independent of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_WILDCARD_STARTS = frozenset("*?[")
_SEGMENT = r"(?!\.)[^/]+"


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_segments(value: str, kind: str) -> list[str]:
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise PathGlobError(f"{kind} {value!r} contains control characters")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} {value!r} must be relative")
    segments = value.split("/")
    for segment in segments:
        if not segment:
            raise PathGlobError(f"{kind} {value!r} contains an empty segment")
        if segment in (".", ".."):
            raise PathGlobError(f"{kind} {value!r} contains a {segment!r} segment")
    return segments


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path.

    Backslashes are rejected because they act as separators on Windows and
    could smuggle a ``..`` segment past the check.
    """
    _check_segments(path, "path")
    if "\\" in path:
        raise PathGlobError(f"path {path!r} must not contain backslashes")
    return path


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opening at ``start``; return regex and end index."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        low = segment[index]
        if index + 2 < len(segment) and segment[index + 1] == "-" and segment[index + 2] != "]":
            high = segment[index + 2]
            if low > high:
                raise PathGlobError(f"pattern {pattern!r} has an invalid range {low}-{high}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 3
        else:
            items.append(re.escape(low))
            index += 1
        first = False
    if index >= len(segment):
        raise PathGlobError(f"pattern {pattern!r} has an unterminated '['")
    body = "".join(items)
    return (f"[^/{body}]" if negated else f"[{body}]"), index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    parts: list[str] = ["(?!\\.)"] if segment[0] in _WILDCARD_STARTS else []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_RECURSIVE, index):
                raise PathGlobError(f"pattern {pattern!r}: '**' must be a whole segment")
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            translated, index = _translate_class(segment, index, pattern)
            parts.append(translated)
            continue
        elif char == "\\":
            index += 1
            if index == len(segment):
                raise PathGlobError(f"pattern {pattern!r} has a dangling backslash")
            parts.append(re.escape(segment[index]))
        else:
            parts.append(re.escape(char))
        index += 1
    return "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` into a regex that must match a whole path."""
    segments = _check_segments(pattern, "pattern")
    last = len(segments) - 1
    parts: list[str] = []
    for position, segment in enumerate(segments):
        if segment == _RECURSIVE:
            parts.append(f"{_SEGMENT}(?:/{_SEGMENT})*" if position == last else f"(?:{_SEGMENT}/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + ("" if position == last else "/"))
    return re.compile("".join(parts))


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern; a ``negated`` rule deselects the paths it matches."""

    pattern: str
    negated: bool = False
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``text``; a leading ``!`` negates it (write ``\\!`` for a literal one)."""
        if not isinstance(text, str):
            raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
        if not text.startswith(_NEGATION):
            return cls(text)
        pattern = text[len(_NEGATION):]
        if pattern.startswith(_NEGATION):
            raise PathGlobError(f"rule {text!r} is negated twice; escape a literal '!' as '\\!'")
        return cls(pattern, negated=True)

    def matches(self, path: str) -> bool:
        """Return whether the pattern matches the whole of ``path``."""
        return self.regex.fullmatch(validate_path(path)) is not None


def _as_strings(values: Iterable[str], kind: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{kind} must be an iterable of strings, not {type(values).__name__}")
    return tuple(values)


@dataclass(frozen=True)
class GlobMatcher:
    """Ordered rules where the last matching rule decides; no match means not selected."""

    rules: tuple[GlobRule, ...] = ()

    def __post_init__(self) -> None:
        rules = _as_strings(self.rules, "rules")
        for rule in rules:
            if not isinstance(rule, GlobRule):
                raise PathGlobError(f"rules must be GlobRule instances, got {type(rule).__name__}")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_patterns(cls, patterns: Iterable[str]) -> GlobMatcher:
        """Build a matcher from rule strings such as ``["src/**", "!**/*.pyc"]``."""
        return cls(tuple(GlobRule.parse(text) for text in _as_strings(patterns, "patterns")))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` is selected by the rules."""
        validate_path(path)
        selected = False
        for rule in self.rules:
            if rule.regex.fullmatch(path) is not None:
                selected = not rule.negated
        return selected

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected ``paths``, de-duplicated and deterministically sorted.

        Every path is validated first, so one malformed entry fails the call.
        """
        candidates = {validate_path(path) for path in _as_strings(paths, "paths")}
        return tuple(sorted((path for path in candidates if self.matches(path)), key=sort_key))


def sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment (``a/b`` before ``a-b``)."""
    return tuple(path.split("/"))


def match_path(pattern: str, path: str) -> bool:
    """Return whether a single, non-negated glob ``pattern`` matches ``path``."""
    return GlobRule(pattern).matches(path)


def filter_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return ``paths`` selected by the ordered rule strings ``patterns``, sorted."""
    return GlobMatcher.from_patterns(patterns).filter(paths)
