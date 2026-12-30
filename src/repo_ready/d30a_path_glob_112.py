"""POSIX glob matching for repository-relative paths (variant d30a-112).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches one
  character, and ``[...]`` matches one character from a set (``[!...]``
  negates the set, ``a-z`` is a range, a leading ``]`` is literal).  None of
  them ever match ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments; as the
  last segment it matches one or more, so ``src/**`` covers everything below
  ``src`` but not ``src`` itself.
* ``\\`` escapes the next character, so ``\\*`` matches a literal ``*``.
* Following POSIX, a leading ``.`` in a segment is only matched by a literal
  ``.``: wildcards, bracket sets and ``**`` never match hidden names.

Paths and patterns are relative and normalised: absolute paths, empty
segments, ``.`` segments, backslashes and control characters are rejected,
and any ``..`` segment is refused as path traversal.

A :class:`GlobRule` is a pattern optionally prefixed with ``!`` to negate it.
:func:`match_paths` applies rules in order and the last rule that matches a
path decides whether it is selected (``!`` deselects), like ``.gitignore``.
Results are de-duplicated and sorted by path segments, so ``a/b`` sorts
before ``a-b`` and output never depends on input order.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_NO_LEADING_DOT = r"(?!\.)"
_SEGMENT = _NO_LEADING_DOT + r"[^/]+"
# A non-final ``**``: zero or more whole segments, each followed by ``/``.
_RECURSIVE_PREFIX = rf"(?:{_SEGMENT}/)*"
# A final ``**``: one or more whole segments.
_RECURSIVE_TAIL = rf"{_SEGMENT}(?:/{_SEGMENT})*"


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that selects paths, or deselects them when ``negated``."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``text`` as a rule; a leading ``!`` negates the pattern.

        Use ``\\!`` to match a name that really starts with ``!``.
        """
        if not isinstance(text, str):
            raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            return cls(text[1:], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether the pattern matches ``path`` (ignoring negation)."""
        return self._regex.fullmatch(validate_path(path)) is not None


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a normalised relative POSIX path."""
    if not isinstance(path, str):
        raise PathGlobError(f"path must be a string, got {type(path).__name__}")
    for segment in _split(path, "path"):
        if segment in (".", ".."):
            _reject_dot_segment(segment, "path", path)
    return path


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` to a regex that must match a whole path."""
    if not isinstance(pattern, str):
        raise PathGlobError(f"pattern must be a string, got {type(pattern).__name__}")
    segments = _split(pattern, "pattern")
    parts: list[str] = []
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == _RECURSIVE:
            parts.append(_RECURSIVE_TAIL if last else _RECURSIVE_PREFIX)
            continue
        if segment in (".", ".."):
            _reject_dot_segment(segment, "pattern", pattern)
        parts.append(_translate_segment(segment, pattern))
        if not last:
            parts.append("/")
    return re.compile("".join(parts))


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``pattern`` matches the whole of ``path``.

    ``!`` has no special meaning here; use :class:`GlobRule` for negation.
    """
    regex = compile_pattern(pattern)
    return regex.fullmatch(validate_path(path)) is not None


def parse_rules(rules: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse rule strings (or pass through :class:`GlobRule`), keeping order."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise PathGlobError("rules must be an iterable of strings or GlobRule objects")
    return tuple(rule if isinstance(rule, GlobRule) else GlobRule.parse(rule) for rule in rules)


def is_selected(rules: Iterable[str | GlobRule], path: str) -> bool:
    """Return whether the last rule matching ``path`` is a non-negated one."""
    return _is_selected(parse_rules(rules), validate_path(path))


def match_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct ``paths`` selected by ``rules``, sorted by segment."""
    parsed = parse_rules(rules)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of strings")
    candidates = {validate_path(path) for path in paths}
    selected = (path for path in candidates if _is_selected(parsed, path))
    return tuple(sorted(selected, key=_sort_key))


def _is_selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    for rule in reversed(rules):
        if rule._regex.fullmatch(path) is not None:
            return not rule.negated
    return False


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _split(text: str, kind: str) -> list[str]:
    if not text:
        raise PathGlobError(f"{kind} must not be empty")
    bad = next((char for char in text if unicodedata.category(char) == "Cc"), None)
    if bad is not None:
        raise PathGlobError(f"{kind} {text!r} contains control character {bad!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{kind} {text!r} must be relative")
    segments = text.split("/")
    if "" in segments:
        raise PathGlobError(f"{kind} {text!r} has an empty segment")
    if kind == "path" and "\\" in text:
        raise PathGlobError(f"path {text!r} must use '/' separators, not backslashes")
    return segments


def _reject_dot_segment(segment: str, kind: str, text: str) -> None:
    if segment == "..":
        raise PathGlobError(f"{kind} {text!r} escapes the root with '..'")
    raise PathGlobError(f"{kind} {text!r} has a '.' segment")


def _translate_segment(segment: str, pattern: str) -> str:
    """Translate one non-``**`` pattern segment to a regex fragment."""
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            if segment.startswith(_RECURSIVE, index):
                raise PathGlobError(f"pattern {pattern!r}: '**' must be a whole segment")
            out.append(_wildcard(index, "[^/]*"))
            index += 1
        elif char == "?":
            out.append(_wildcard(index, "[^/]"))
            index += 1
        elif char == "[":
            bracket, end = _translate_bracket(segment, index, pattern)
            out.append(_wildcard(index, bracket))
            index = end
        elif char == "\\":
            if index + 1 == len(segment):
                raise PathGlobError(f"pattern {pattern!r} ends with a dangling '\\'")
            out.append(re.escape(segment[index + 1]))
            index += 2
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _wildcard(position: int, fragment: str) -> str:
    """Prefix a wildcard at the start of a segment so it cannot match a leading dot."""
    return _NO_LEADING_DOT + fragment if position == 0 else fragment


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` set at ``segment[start]``; return it and the next index."""
    unclosed = PathGlobError(f"pattern {pattern!r} has an unclosed '['")
    index = start + 1
    negate = index < len(segment) and segment[index] == "!"
    if negate:
        index += 1
    members: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        low = segment[index]
        if low == "\\":
            if index + 1 == len(segment):
                raise unclosed
            index += 1
            low = segment[index]
        index += 1
        first = False
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high = segment[index + 1]
            if high == "\\":
                if index + 2 == len(segment):
                    raise unclosed
                high = segment[index + 2]
                index += 1
            if high < low:
                raise PathGlobError(f"pattern {pattern!r} has reversed range {low!r}-{high!r}")
            members.append(f"{re.escape(low)}-{re.escape(high)}")
            index += 2
        else:
            members.append(re.escape(low))
    if index >= len(segment):
        raise unclosed
    body = "".join(members)
    return (f"[^/{body}]" if negate else f"[{body}]"), index + 1
