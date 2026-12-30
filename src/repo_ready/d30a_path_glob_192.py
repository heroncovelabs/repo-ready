"""POSIX glob matching for repository paths (variant d30a-192).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character, and ``[...]`` matches one character from a set (``[!...]`` or
  ``[^...]`` negates it).  None of them ever match ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments; at the
  end of a pattern it matches one or more, so ``src/**`` selects everything
  below ``src`` but not ``src`` itself.
* A backslash makes the next character literal (``\\*`` matches ``*``).
* As in POSIX, a segment starting with ``.`` is only matched by a pattern
  segment that starts with a literal ``.``; wildcards and ``**`` skip it.

Rules are patterns optionally prefixed with ``!``.  :func:`filter_paths`
applies them in order and the last rule that matches a path decides whether it
is selected, so a later ``!`` rule excludes and a later plain rule
re-includes.  Results are de-duplicated and sorted segment by segment.

Absolute paths, ``.``/``..`` segments, empty segments, backslashes in paths
and control characters are rejected with :class:`PathGlobError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_RECURSIVE = "**"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_NO_LEADING_DOT = r"(?!\.)"
_SEGMENT = _NO_LEADING_DOT + r"[^/]+"


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if any(unicodedata.category(char) == "Cc" for char in value):
        raise PathGlobError(f"{what} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{what} must be relative: {value!r}")
    if "" in value.split("/"):
        raise PathGlobError(f"{what} must not contain empty segments: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a clean relative POSIX path, else raise."""
    text = _check_text(path, "path")
    if "\\" in text:
        raise PathGlobError(f"path must use '/' separators: {text!r}")
    if any(segment in _TRAVERSAL_SEGMENTS for segment in text.split("/")):
        raise PathGlobError(f"path must not contain '.' or '..' segments: {text!r}")
    return text


def _bracket_regex(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` set opening at ``segment[start]``.

    Returns the regex class and the index just past the closing ``]``.
    """
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise PathGlobError(f"unclosed '[' in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise PathGlobError(f"dangling '\\' in pattern: {pattern!r}")
            char = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            end = segment[index + 1]
            index += 2
            if end == "\\":
                if index >= len(segment):
                    raise PathGlobError(f"dangling '\\' in pattern: {pattern!r}")
                end = segment[index]
                index += 1
            if end < char:
                raise PathGlobError(f"reversed range {char}-{end} in pattern: {pattern!r}")
            members.append(f"{re.escape(char)}-{re.escape(end)}")
        else:
            members.append(re.escape(char))
    body = "".join(members)
    return (f"[^/{body}]" if negated else f"[{body}]"), index + 1


def _segment_regex(segment: str, pattern: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if index + 1 < len(segment) and segment[index + 1] == "*":
                raise PathGlobError(f"'**' must be a whole segment: {pattern!r}")
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _bracket_regex(segment, index, pattern)
            parts.append(regex)
        elif char == "\\":
            if index + 1 >= len(segment):
                raise PathGlobError(f"dangling '\\' in pattern: {pattern!r}")
            parts.append(re.escape(segment[index + 1]))
            index += 2
        else:
            parts.append(re.escape(char))
            index += 1
    regex = "".join(parts)
    if segment[0] in "*?[":
        regex = _NO_LEADING_DOT + regex
    return regex


def compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` (without ``!``) into a full-match regex."""
    return _compile(_check_text(pattern, "pattern"))


@lru_cache(maxsize=512)
def _compile(text: str) -> re.Pattern[str]:
    if text.startswith("!"):
        raise PathGlobError(f"pattern must not start with '!' (escape it as '\\!'): {text!r}")
    segments = text.split("/")
    parts: list[str] = []
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment.replace("\\", "") in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"pattern must not contain '.' or '..' segments: {text!r}")
        if segment == _RECURSIVE:
            parts.append(f"{_SEGMENT}(?:/{_SEGMENT})*" if last else f"(?:{_SEGMENT}/)*")
            continue
        parts.append(_segment_regex(segment, text))
        if not last:
            parts.append("/")
    return re.compile("".join(parts))


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that selects paths, or excludes them when ``negated``."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        compile_glob(self.pattern)

    def matches(self, path: str) -> bool:
        """Return whether the pattern matches ``path`` (ignoring negation)."""
        return compile_glob(self.pattern).fullmatch(validate_path(path)) is not None

    def __str__(self) -> str:
        return f"!{self.pattern}" if self.negated else self.pattern


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if isinstance(text, str) and text.startswith("!"):
        return GlobRule(text[1:], negated=True)
    return GlobRule(_check_text(text, "rule"))


def match_path(pattern: str, path: str) -> bool:
    """Return whether glob ``pattern`` matches the whole of ``path``."""
    return compile_glob(pattern).fullmatch(validate_path(path)) is not None


def _to_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    if isinstance(rules, str):
        raise PathGlobError("rules must be an iterable of rules, not a single string")
    return tuple(rule if isinstance(rule, GlobRule) else parse_rule(rule) for rule in rules)


def _selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    selected = False
    for rule in rules:
        if compile_glob(rule.pattern).fullmatch(path) is not None:
            selected = not rule.negated
    return selected


def is_selected(rules: Iterable[str | GlobRule], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a non-negated one."""
    return _selected(_to_rules(rules), validate_path(path))


def path_sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment (``a/b`` before ``a-b``)."""
    return tuple(validate_path(path).split("/"))


def filter_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the de-duplicated, sorted ``paths`` selected by ``rules``.

    Every rule and path is validated before any matching, so one malformed
    entry rejects the whole call.
    """
    parsed = _to_rules(rules)
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of paths, not a single string")
    candidates = {validate_path(path) for path in paths}
    return tuple(sorted((path for path in candidates if _selected(parsed, path)), key=path_sort_key))
