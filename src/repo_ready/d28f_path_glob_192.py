"""POSIX-style glob matching for repository-relative paths (variant d28f-192).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` matches
  exactly one; neither ever crosses ``/``.
* ``[...]`` matches one character from a bracket expression; ``[!...]`` or
  ``[^...]`` negates it, a leading ``]`` is literal and ``a-z`` is a range.
* ``\\`` escapes the next character so it matches literally.
* A segment that is exactly ``**`` matches zero or more whole segments; as the
  final segment it matches one or more, so ``src/**`` covers everything below
  ``src`` but not ``src`` itself.  ``**`` inside a longer segment is rejected.
* As in POSIX ``glob``, wildcards never match a leading ``.`` in a segment;
  dotfiles must be named explicitly (``.*``, ``.github/**``).

Paths and patterns must be relative POSIX paths: absolute paths, empty
segments and ``..`` traversal are rejected with :class:`PathGlobError`, while
``.`` segments are dropped.  :func:`select_paths` applies an ordered list of
rules where a ``!`` prefix negates a rule and the last matching rule wins, and
returns the selected paths de-duplicated and sorted segment by segment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

NEGATION_PREFIX = "!"
_RECURSIVE = "**"
_ANY_SEGMENT = r"(?!\.)[^/]+"
_WILDCARD_STARTS = frozenset("*?[")


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that selects matching paths, or excludes them when ``negated``."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile(_normalize(self.pattern, "pattern"))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return match_path(self.pattern, path)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it.

    Use ``\\!`` to match a path that literally starts with ``!``.
    """
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
    if text.startswith(NEGATION_PREFIX):
        return GlobRule(text[len(NEGATION_PREFIX) :], negated=True)
    return GlobRule(text)


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized relative POSIX path.

    ``.`` segments are dropped; absolute paths, empty segments, ``..``
    traversal and NUL characters raise :class:`PathGlobError`.
    """
    return _normalize(path, "path")


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    regex = _compile(_normalize(pattern, "pattern"))
    return regex.fullmatch(normalize_path(path)) is not None


def select_paths(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Rules are applied in order and the last rule matching a path decides:
    a plain rule selects it and a negated rule excludes it.  Paths matched by
    no rule are excluded.  Results are sorted by their segments, so
    ``a/b`` sorts before ``a-b``.
    """
    parsed = tuple(_coerce_rule(rule) for rule in _require_iterable(rules, "rules"))
    normalized = {normalize_path(path) for path in _require_iterable(paths, "paths")}
    selected = [path for path in normalized if _is_selected(path, parsed)]
    return tuple(sorted(selected, key=_sort_key))


def _is_selected(path: str, rules: tuple[GlobRule, ...]) -> bool:
    for rule in reversed(rules):
        if rule.matches(path):
            return not rule.negated
    return False


def _coerce_rule(rule: str | GlobRule) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    return parse_rule(rule)


def _require_iterable(values: object, name: str) -> Iterable:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathGlobError(f"{name} must be an iterable of strings, not {type(values).__name__}")
    return values


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _normalize(value: str, kind: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{kind} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{kind} must not contain NUL characters: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {value!r}")
    segments = value.split("/")
    if "" in segments:
        raise PathGlobError(f"{kind} must not contain empty segments: {value!r}")
    if ".." in segments:
        raise PathGlobError(f"{kind} must not traverse upwards with '..': {value!r}")
    kept = [segment for segment in segments if segment != "."]
    if not kept:
        raise PathGlobError(f"{kind} must name something below the root: {value!r}")
    return "/".join(kept)


@lru_cache(maxsize=256)
def _compile(pattern: str) -> re.Pattern[str]:
    segments: list[str] = []
    for segment in pattern.split("/"):
        if segment == _RECURSIVE and segments and segments[-1] == _RECURSIVE:
            continue  # "**/**" is equivalent to "**"
        segments.append(segment)
    parts: list[str] = []
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == _RECURSIVE:
            parts.append(f"(?:{_ANY_SEGMENT}/)*{_ANY_SEGMENT}" if last else f"(?:{_ANY_SEGMENT}/)*")
        else:
            parts.append(_translate_segment(segment, pattern) + ("" if last else "/"))
    return re.compile("".join(parts))


def _translate_segment(segment: str, pattern: str) -> str:
    if _RECURSIVE in segment:
        raise PathGlobError(f"'**' must be a whole path segment in pattern {pattern!r}")
    out = ["(?!\\.)"] if segment[0] in _WILDCARD_STARTS else []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise PathGlobError(f"dangling escape in pattern {pattern!r}")
            out.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            out.append("[^/]*")
            index += 1
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index, pattern)
            out.append(bracket)
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]``; return it and the next index."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    body_start = index
    if index < len(segment) and segment[index] == "]":
        index += 1  # a leading "]" is a literal member
    while index < len(segment) and segment[index] != "]":
        index += 1
    if index >= len(segment):
        raise PathGlobError(f"unterminated '[' in pattern {pattern!r}")
    body = segment[body_start:index]
    members = "".join(
        "-" if char == "-" and 0 < position < len(body) - 1 else re.escape(char)
        for position, char in enumerate(body)
    )
    regex = f"[^/{members}]" if negated else f"[{members}]"
    try:
        re.compile(regex)
    except re.error as exc:
        raise PathGlobError(f"invalid bracket expression in pattern {pattern!r}: {exc}") from None
    return regex, index + 1
