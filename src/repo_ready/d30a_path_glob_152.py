"""POSIX glob matching for repository-relative paths (variant d30a-152).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters and ``?`` matches one character;
  neither crosses ``/``.
* ``[...]`` is a bracket expression with ranges (``a-z``) and negation
  (``[!...]`` or ``[^...]``); a ``]`` placed first is literal.
* ``\\`` escapes the next character.
* A segment that is exactly ``**`` matches zero or more whole segments; at
  the end of a pattern it matches one or more, so ``src/**`` selects
  everything below ``src`` but not ``src`` itself.
* As in POSIX, a leading ``.`` in a segment is only matched by a literal
  ``.``: ``*`` and ``**`` never select hidden files or directories.

A rule is a pattern optionally prefixed with ``!`` to negate it.
:func:`filter_paths` applies rules in order and the last matching rule
decides, so ``["src/**", "!src/gen/**"]`` selects ``src`` minus ``src/gen``.

Paths and patterns must be relative POSIX paths without empty, ``.`` or
``..`` segments; anything else raises :class:`GlobError`.  Results are
de-duplicated and sorted segment by segment, so the output never depends on
input order.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_ANY_SEGMENT = r"(?!\.)[^/]+"
# C0/C1 controls and DEL, plus Unicode line and paragraph separators.
_CONTROL_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern, optionally negated.

    The pattern is compiled at construction time, so an invalid pattern
    raises :class:`GlobError` immediately.
    """

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "_regex", _compile(_check_text(self.pattern, "pattern")))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return self._regex.fullmatch(validate_path(path)) is not None


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` as a rule; a leading ``!`` negates it.

    Use ``\\!`` to match a literal leading ``!``.
    """
    text = _check_text(text, "rule")
    if not text.startswith(_NEGATION):
        return GlobRule(text)
    pattern = text[len(_NEGATION):]
    if not pattern:
        raise GlobError("negated rule '!' has no pattern")
    if pattern.startswith(_NEGATION):
        raise GlobError(f"rule {text!r} is negated more than once")
    return GlobRule(pattern, negated=True)


def parse_rules(texts: Iterable[str | GlobRule]) -> tuple[GlobRule, ...]:
    """Parse a sequence of rule strings, passing :class:`GlobRule` through."""
    return tuple(
        item if isinstance(item, GlobRule) else parse_rule(item)
        for item in _check_iterable(texts, "rules")
    )


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the (non-negated) glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def filter_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    A path is selected when the last rule matching it is not negated; a path
    no rule matches is not selected.  All paths are validated, even when
    ``rules`` is empty.
    """
    parsed = parse_rules(rules)
    candidates = {validate_path(path) for path in _check_iterable(paths, "paths")}
    selected = [path for path in candidates if _is_selected(parsed, path)]
    return tuple(sorted(selected, key=_sort_key))


def validate_path(path: str) -> str:
    """Return ``path`` if it is a safe relative POSIX path, else raise."""
    path = _check_text(path, "path")
    if "\\" in path:
        raise GlobError(f"path {path!r} must use '/' as separator")
    _check_segments(path.split("/"), "path", path)
    return path


def _is_selected(rules: tuple[GlobRule, ...], path: str) -> bool:
    for rule in reversed(rules):
        if rule._regex.fullmatch(path) is not None:
            return not rule.negated
    return False


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _check_iterable(values: Iterable[object], name: str) -> list[object]:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{name} must be an iterable of strings, not a single string")
    try:
        return list(values)
    except TypeError:
        raise GlobError(f"{name} must be an iterable of strings") from None


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{name} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{name} must not be empty")
    if value != value.strip():
        raise GlobError(f"{name} {value!r} has leading or trailing whitespace")
    if any(unicodedata.category(char) in _CONTROL_CATEGORIES for char in value):
        raise GlobError(f"{name} {value!r} contains control characters")
    return value


def _check_segments(segments: list[str], name: str, value: str) -> None:
    if not segments[0]:
        raise GlobError(f"{name} {value!r} must be relative")
    for segment in segments:
        if not segment:
            raise GlobError(f"{name} {value!r} has an empty segment")
        if segment in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"{name} {value!r} contains traversal segment {segment!r}")


@lru_cache(maxsize=256)
def _compile(pattern: str) -> re.Pattern[str]:
    segments = pattern.split("/")
    _check_segments(segments, "pattern", pattern)
    parts: list[str] = []
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            if index == last:
                parts.append(f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*")
            else:
                parts.append(f"(?:{_ANY_SEGMENT}/)*")
            continue
        parts.append(_translate_segment(segment, pattern))
        if index != last:
            parts.append("/")
    return re.compile("".join(parts))


def _translate_segment(segment: str, pattern: str) -> str:
    out: list[str] = []
    literal: list[str] = []
    is_literal = True
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise GlobError(f"pattern {pattern!r} ends a segment with a dangling '\\'")
            escaped = segment[index + 1]
            out.append(re.escape(escaped))
            literal.append(escaped)
            index += 2
        elif char == "*":
            if segment.startswith("*", index + 1):
                raise GlobError(f"pattern {pattern!r}: '**' must be a whole path segment")
            out.append("[^/]*")
            is_literal = False
            index += 1
        elif char == "?":
            out.append("[^/]")
            is_literal = False
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index, pattern)
            out.append(bracket)
            is_literal = False
        else:
            out.append(re.escape(char))
            literal.append(char)
            index += 1
    text = "".join(literal)
    if is_literal and text in _TRAVERSAL_SEGMENTS:
        raise GlobError(f"pattern {pattern!r} contains traversal segment {text!r}")
    if out[0] != re.escape("."):
        out.insert(0, r"(?!\.)")
    return "".join(out)


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]``.

    Returns the regex class and the index just past the closing ``]``.
    """
    unterminated = f"pattern {pattern!r} has an unterminated '['"
    index = start + 1
    negate = segment[index:index + 1] in ("!", "^")
    if negate:
        index += 1
    items: list[str] = []
    while True:
        if index >= len(segment):
            raise GlobError(unterminated)
        if segment[index] == "]" and items:
            break
        if segment[index] == "[" and segment[index + 1:index + 2] in (":", "=", "."):
            raise GlobError(f"pattern {pattern!r}: POSIX character classes are not supported")
        low, index = _bracket_char(segment, index, unterminated)
        if segment[index:index + 1] == "-" and segment[index + 1:index + 2] not in ("", "]"):
            high, index = _bracket_char(segment, index + 1, unterminated)
            if high < low:
                raise GlobError(f"pattern {pattern!r} has reversed range {low!r}-{high!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    body = "".join(items)
    return (f"[^/{body}]" if negate else f"[{body}]"), index + 1


def _bracket_char(segment: str, index: int, unterminated: str) -> tuple[str, int]:
    if segment[index] != "\\":
        return segment[index], index + 1
    if index + 1 >= len(segment):
        raise GlobError(unterminated)
    return segment[index + 1], index + 2
