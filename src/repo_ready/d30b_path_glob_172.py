"""POSIX-style glob matching with ``**``, negation rules and traversal rejection.

Variant d30b-172 of the path_glob utility.  Standard library only, pure and
deterministic.

Paths
-----
A path is a non-empty, repository-relative POSIX path such as ``src/a.py``.
It must not be absolute, end with ``/``, contain empty segments (``a//b``),
``.`` or ``..`` segments, backslashes or control characters.  Anything else
raises :class:`PathGlobError`.

Patterns
--------
Patterns are matched against the whole path, segment by segment:

* ``*`` matches any run of characters within one segment (possibly empty);
* ``?`` matches exactly one character within one segment;
* ``[abc]``, ``[a-z]`` and ``[!abc]`` / ``[^abc]`` match one character from
  (or not from) a set; a ``]`` placed first is a literal member;
* ``**`` as a whole segment matches zero or more whole segments, so ``**/b``
  matches ``b`` and ``a/**`` matches ``a`` and everything below it;
* ``\\`` makes the next character literal.

Wildcards match a leading ``.`` like any other character.  Patterns follow the
same structural rules as paths (no absolute, empty, ``.`` or ``..`` segments),
and ``**`` mixed with other characters in a segment, unterminated or empty
character classes, reversed ranges, ``/`` inside a class and a trailing
backslash are rejected.

Rules
-----
A rule is a pattern, optionally prefixed with ``!`` to negate it.  When rules
are applied to paths the last matching rule wins: a path is selected when that
rule is not negated.  ``\\!`` at the start of a rule matches a literal ``!``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "GlobRule",
    "PathGlobError",
    "compile_pattern",
    "match_path",
    "parse_rule",
    "parse_rules",
    "select_paths",
    "sort_paths",
    "validate_path",
]

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ANY_SEGMENTS = "(?:[^/]+/)*"


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rules."""


def _check_structure(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise PathGlobError(f"{kind} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    for segment in value.split("/"):
        if not segment:
            raise PathGlobError(f"{kind} must not contain empty segments: {value!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{kind} must not contain '.' or '..' segments: {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    path = _check_structure(path, "path")
    if "\\" in path:
        raise PathGlobError(f"path must not contain backslashes: {path!r}")
    return path


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the class opening at ``segment[start]``; return regex and next index."""
    i = start + 1
    negated = i < len(segment) and segment[i] in "!^"
    if negated:
        i += 1
    members: list[str] = []
    first = True
    while i < len(segment) and (first or segment[i] != "]"):
        first = False
        char = segment[i]
        if i + 2 < len(segment) and segment[i + 1] == "-" and segment[i + 2] != "]":
            end = segment[i + 2]
            if ord(end) < ord(char):
                raise PathGlobError(f"reversed range {char}-{end} in pattern: {pattern!r}")
            members.append(f"{re.escape(char)}-{re.escape(end)}")
            i += 3
        else:
            members.append(re.escape(char))
            i += 1
    if i >= len(segment):
        raise PathGlobError(f"unterminated character class in pattern: {pattern!r}")
    body = "".join(members)
    return (f"[^/{body}]" if negated else f"[{body}]"), i + 1


def _translate_segment(segment: str, pattern: str) -> str:
    parts: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "\\":
            if i + 1 >= len(segment):
                raise PathGlobError(f"trailing backslash in pattern: {pattern!r}")
            parts.append(re.escape(segment[i + 1]))
            i += 2
        elif char == "*":
            if segment.startswith("*", i + 1):
                raise PathGlobError(f"'**' must be a whole segment in pattern: {pattern!r}")
            parts.append("[^/]*")
            i += 1
        elif char == "?":
            parts.append("[^/]")
            i += 1
        elif char == "[":
            translated, i = _translate_class(segment, i, pattern)
            parts.append(translated)
        else:
            parts.append(re.escape(char))
            i += 1
    return "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` into a regex matched against ``path + "/"``."""
    _check_structure(pattern, "pattern")
    pieces: list[str] = []
    for segment in pattern.split("/"):
        if segment == "**":
            if not pieces or pieces[-1] != _ANY_SEGMENTS:
                pieces.append(_ANY_SEGMENTS)
        else:
            pieces.append(_translate_segment(segment, pattern) + "/")
    return re.compile("".join(pieces))


def match_path(path: str, pattern: str) -> bool:
    """Return whether the whole ``path`` matches the glob ``pattern``."""
    validate_path(path)
    return compile_pattern(pattern).fullmatch(path + "/") is not None


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        validate_path(path)
        return self._regex.fullmatch(path + "/") is not None


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith("!"):
        return GlobRule(text[1:], negated=True)
    return GlobRule(text)


def _require_iterable(values: object, kind: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{kind} must be an iterable of strings, got {type(values).__name__}")
    return values


def parse_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse rule strings (or pass through :class:`GlobRule` objects) in order."""
    return tuple(
        rule if isinstance(rule, GlobRule) else parse_rule(rule)
        for rule in _require_iterable(rules, "rules")
    )


def sort_paths(paths: Iterable[str]) -> list[str]:
    """Return the unique valid ``paths`` sorted segment by segment."""
    unique = {validate_path(path) for path in _require_iterable(paths, "paths")}
    return sorted(unique, key=lambda path: path.split("/"))


def select_paths(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> list[str]:
    """Return the sorted unique ``paths`` selected by ``rules``; the last match wins."""
    parsed = parse_rules(rules)
    selected = []
    for path in sort_paths(paths):
        included = False
        for rule in parsed:
            if rule.matches(path):
                included = not rule.negated
        if included:
            selected.append(path)
    return selected
