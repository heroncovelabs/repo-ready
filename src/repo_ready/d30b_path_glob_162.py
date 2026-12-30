"""POSIX glob matching for relative repository paths (variant d30b-162).

Patterns are matched against whole ``/``-separated relative paths:

* ``*`` matches any run of characters within one segment and ``?`` matches
  exactly one character; neither crosses ``/``.
* ``[abc]``, ``[a-z]`` and ``[!abc]`` are bracket expressions matching one
  character.  A ``]`` directly after ``[`` or ``[!`` is literal, as is a
  ``-`` at either end.  Ranges must be ascending and must not span ``/``;
  POSIX character classes such as ``[:alpha:]`` are not supported.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* A segment that is exactly ``**`` matches zero or more whole segments; as
  the last segment it matches one or more, so ``src/**`` matches everything
  below ``src`` but not ``src`` itself.
* As in POSIX, a leading ``.`` in a segment is only matched by a literal
  ``.``: wildcards, bracket expressions and ``**`` never match hidden names.

A rule is a pattern optionally prefixed with ``!`` to negate it (write ``\\!``
for a literal leading ``!``).  :func:`filter_paths` applies rules in order and
the last rule matching a path decides whether it is selected.

Patterns and paths are validated strictly: they must be non-empty, relative
and free of control characters, empty segments and ``.``/``..`` segments, so
traversal outside the repository cannot be expressed.  Invalid input raises
:class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_NO_DOT = r"(?!\.)"
_ANY_SEGMENT = _NO_DOT + r"[^/]+"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern."""
        return self._regex.fullmatch(validate_path(path)) is not None


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise GlobError("rule must be a string")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION) :], negated=True)
    return GlobRule(text)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    for segment in _split(path, "path"):
        if segment in (".", ".."):
            raise GlobError("path must not contain '.' or '..' segments")
    return path


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` into a regex for use with ``fullmatch``."""
    segments = _split(pattern, "pattern")
    body = ""
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment in (".", ".."):
            raise GlobError("pattern must not contain '.' or '..' segments")
        if segment == _RECURSIVE:
            if index > 0 and segments[index - 1] == _RECURSIVE:
                raise GlobError("pattern must not repeat '**' segments")
            body += f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*" if last else f"(?:{_ANY_SEGMENT}/)*"
        else:
            body += _segment_regex(segment) + ("" if last else "/")
    return re.compile(body)


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def filter_paths(rules: Sequence[str | GlobRule], paths: Sequence[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Rules are applied in order and the last one matching a path wins: the
    path is selected if that rule is not negated.  Paths matched by no rule
    are not selected.  Results are sorted segment by segment, so a directory's
    contents stay grouped together.
    """
    compiled = [
        rule if isinstance(rule, GlobRule) else parse_rule(rule)
        for rule in _sequence(rules, "rules")
    ]
    selected = set()
    for path in _sequence(paths, "paths"):
        validate_path(path)
        verdict = False
        for rule in compiled:
            if rule.matches(path):
                verdict = not rule.negated
        if verdict:
            selected.add(path)
    return tuple(sorted(selected, key=lambda path: path.split("/")))


def _sequence(values: object, name: str) -> Sequence[object]:
    if not isinstance(values, (list, tuple)):
        raise GlobError(f"{name} must be a list or tuple")
    return values


def _split(value: object, name: str) -> list[str]:
    if not isinstance(value, str):
        raise GlobError(f"{name} must be a string")
    if not value:
        raise GlobError(f"{name} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{name} must not contain control characters")
    if value.startswith("/"):
        raise GlobError(f"{name} must be relative")
    segments = value.split("/")
    if "" in segments:
        raise GlobError(f"{name} must not contain empty segments")
    return segments


def _segment_regex(segment: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        guard = _NO_DOT if index == 0 else ""
        if char == "*":
            if segment.startswith(_RECURSIVE, index):
                raise GlobError("'**' must be a whole path segment")
            parts.append(guard + "[^/]*")
        elif char == "?":
            parts.append(guard + "[^/]")
        elif char == "[":
            bracket, index = _bracket_regex(segment, index)
            parts.append(guard + bracket)
            continue
        elif char == "\\":
            if index + 1 == len(segment):
                raise GlobError("pattern segment must not end with '\\'")
            index += 1
            parts.append(re.escape(segment[index]))
        else:
            parts.append(re.escape(char))
        index += 1
    return "".join(parts)


def _bracket_regex(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]``; return it and the next index."""
    begin = start + 1
    negated = segment.startswith(_NEGATION, begin)
    if negated:
        begin += 1
    end = segment.find("]", begin + 1 if segment.startswith("]", begin) else begin)
    if end == -1:
        raise GlobError("unterminated bracket expression")
    contents = segment[begin:end]
    if "[:" in contents:
        raise GlobError("character classes are not supported")
    items: list[str] = []
    index = 0
    while index < len(contents):
        low = contents[index]
        if index + 2 < len(contents) and contents[index + 1] == "-":
            high = contents[index + 2]
            if low > high:
                raise GlobError("bracket range must be ascending")
            if low <= "/" <= high:
                raise GlobError("bracket range must not span '/'")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 3
        else:
            items.append(re.escape(low))
            index += 1
    joined = "".join(items)
    return (f"[^/{joined}]" if negated else f"[{joined}]"), end + 1
