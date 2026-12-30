"""POSIX-style glob matching for repository-relative paths (variant d30a-232).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character, and ``[...]`` matches one character from a set (``[!...]`` or
  ``[^...]`` negates it, ``a-z`` is a range).  None of them cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments; as the
  last segment it matches one or more, so ``src/**`` covers everything below
  ``src`` but not ``src`` itself.  ``**`` mixed with other text (``a**``) is
  rejected.
* As in POSIX, wildcards never match a leading ``.`` of a segment, so hidden
  files and directories must be named explicitly (``.github/*``).
* ``\\`` escapes the next character.

:func:`filter_paths` applies an ordered list of rules; a rule starting with
``!`` is a negation.  The last rule that matches a path decides whether it is
selected, and the result is de-duplicated and sorted segment by segment.

Paths and patterns must be relative POSIX paths without empty, ``.`` or
``..`` segments, so nothing can escape the repository root.  Every invalid
value raises :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_WILDCARD_STARTS = frozenset("*?[")
_NO_LEADING_DOT = r"(?!\.)"
_ANY_SEGMENT = _NO_LEADING_DOT + r"[^/]+"


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One selection rule: a glob ``pattern``, optionally ``negated``."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        compile_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return compile_pattern(self.pattern).fullmatch(validate_path(path)) is not None


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it.

    Use ``\\!`` to match a name that really starts with ``!``.
    """
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path."""
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    _check_segments(path, "path")
    return path


def match_path(pattern: str, path: str) -> bool:
    """Return whether the whole of ``path`` matches the glob ``pattern``."""
    return compile_pattern(pattern).fullmatch(validate_path(path)) is not None


def sort_paths(paths: Iterable[str]) -> list[str]:
    """Return the unique valid ``paths`` sorted segment by segment.

    Comparing split segments keeps a directory's contents together:
    ``a/b`` sorts before ``a-b`` even though ``"/" > "-"``.
    """
    unique = {validate_path(path) for path in _as_items(paths, "paths")}
    return sorted(unique, key=lambda path: path.split("/"))


def filter_paths(rules: Sequence[str | GlobRule], paths: Iterable[str]) -> list[str]:
    """Return the ``paths`` selected by ``rules``, de-duplicated and sorted.

    Rules are applied in order and the last matching rule wins: a path is
    selected when that rule is not negated.  Paths no rule matches are
    dropped, so empty ``rules`` select nothing.
    """
    parsed = [rule if isinstance(rule, GlobRule) else parse_rule(rule) for rule in _as_items(rules, "rules")]
    selected = []
    for path in sort_paths(paths):
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return selected


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Validate ``pattern`` and return a regex to ``fullmatch`` paths against."""
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    return _compile(pattern)


@lru_cache(maxsize=256)
def _compile(pattern: str) -> re.Pattern[str]:
    segments = _check_segments(pattern, "pattern")
    parts = []
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            if index != last and segments[index + 1] == _RECURSIVE:
                continue  # "**/**" means "**"; collapsing avoids regex backtracking blowup
            if index == last:
                parts.append(f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*")
            else:
                parts.append(f"(?:{_ANY_SEGMENT}/)*")
            continue
        parts.append(_translate_segment(segment))
        if index != last:
            parts.append("/")
    return re.compile("".join(parts))


def _as_items(values: Iterable[object], name: str) -> list:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GlobError(f"{name} must be an iterable of strings, not {type(values).__name__}")
    return list(values)


def _check_segments(value: str, kind: str) -> list[str]:
    if not value:
        raise GlobError(f"{kind} must not be empty")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise GlobError(f"{kind} {value!r} contains control characters")
    if value.startswith("/"):
        raise GlobError(f"{kind} {value!r} must be relative")
    segments = value.split("/")
    for segment in segments:
        if segment == "":
            raise GlobError(f"{kind} {value!r} has an empty segment")
        if segment == "..":
            raise GlobError(f"{kind} {value!r} traverses outside the root")
        if segment == ".":
            raise GlobError(f"{kind} {value!r} has a '.' segment")
    return segments


def _translate_segment(segment: str) -> str:
    if _RECURSIVE in segment:
        raise GlobError(f"'**' must be a whole segment, got {segment!r}")
    parts = [_NO_LEADING_DOT] if segment[0] in _WILDCARD_STARTS else []
    index = 0
    while index < len(segment):
        char = segment[index]
        index += 1
        if char == "\\":
            if index == len(segment):
                raise GlobError(f"segment {segment!r} ends with a dangling escape")
            parts.append(re.escape(segment[index]))
            index += 1
        elif char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            bracket, index = _translate_bracket(segment, index)
            parts.append(bracket)
        else:
            parts.append(re.escape(char))
    return "".join(parts)


def _translate_bracket(segment: str, index: int) -> tuple[str, int]:
    """Translate the ``[...]`` set opening just before ``index``."""
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members: list[str] = []
    first = True
    while True:
        if index == len(segment):
            raise GlobError(f"segment {segment!r} has an unterminated '['")
        char = segment[index]
        if char == "]" and not first:
            index += 1
            break
        first = False
        if char == "\\":
            index += 1
            if index == len(segment):
                raise GlobError(f"segment {segment!r} ends with a dangling escape")
            char = segment[index]
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            index += 1
            if segment[index] == "\\":
                index += 1
                if index == len(segment):
                    raise GlobError(f"segment {segment!r} ends with a dangling escape")
            end = segment[index]
            index += 1
            if end < char:
                raise GlobError(f"segment {segment!r} has a reversed range {char}-{end}")
            members.append(f"{re.escape(char)}-{re.escape(end)}")
        else:
            members.append(re.escape(char))
    body = "".join(members)
    return (f"[^/{body}]" if negated else f"[{body}]"), index
