"""POSIX-style glob matching for repository-relative paths (variant d29a-162).

Paths and patterns are relative, ``/``-separated and validated strictly:

* Paths must be non-empty strings without NUL characters, must not start with
  ``/``, and must not contain empty, ``.`` or ``..`` segments.  A ``..``
  segment is reported as :class:`GlobTraversalError`.
* Patterns follow the same rules.  Inside a segment ``*`` matches any run of
  characters, ``?`` matches exactly one character and ``[...]`` matches one
  character from a set (``[!...]`` negates it, ``a-z`` is a range).  A
  backslash makes the next character literal.  A segment that is exactly
  ``**`` matches zero or more whole path segments.
* POSIX leading-dot rule: a wildcard (or ``**``) never matches a segment that
  starts with ``.``; the pattern must spell the dot itself (``.*``, ``.git``).
* Negation: a pattern written as ``!pattern`` in a rule list removes paths.
  Rules are applied in order and the last rule that matches a path decides
  whether it is selected, so ``["src/**", "!src/gen/**"]`` selects ``src``
  files except generated ones.

Errors: wrong Python types raise :class:`TypeError`; wrong values raise
:class:`GlobError` (a :class:`ValueError`); ``..`` segments raise
:class:`GlobTraversalError`.  Every path and rule is validated, even when it
cannot change the result.  Results are sorted by code point and de-duplicated.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobError",
    "GlobTraversalError",
    "GlobRule",
    "match_path",
    "parse_rule",
    "parse_rules",
    "select_paths",
    "validate_path",
]

_RECURSIVE = "**"
_SEPARATOR = "/"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed paths, patterns or rules."""


class GlobTraversalError(GlobError):
    """Raised when a path or pattern contains a ``..`` segment."""


@dataclass(frozen=True)
class _Segment:
    regex: re.Pattern[str]
    explicit_dot: bool


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL characters")
    return value


def _split_segments(text: str, what: str) -> list[str]:
    """Return the ``/``-separated segments of a validated relative path."""
    if text.startswith(_SEPARATOR):
        raise GlobError(f"{what} must be relative, not absolute: {text!r}")
    segments = text.split(_SEPARATOR)
    for segment in segments:
        if segment == "..":
            raise GlobTraversalError(f"{what} must not contain '..': {text!r}")
        if segment in ("", "."):
            raise GlobError(f"{what} has an empty or '.' segment: {text!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path.

    Raises :class:`TypeError` for non-strings and :class:`GlobError` (or
    :class:`GlobTraversalError` for ``..``) for invalid values.
    """
    text = _check_text(path, "path")
    _split_segments(text, "path")
    return text


def _read_char(text: str, index: int, pattern: str) -> tuple[str, int]:
    """Read one (possibly backslash-escaped) character at ``index``."""
    if text[index] != "\\":
        return text[index], index + 1
    if index + 1 >= len(text):
        raise GlobError(f"pattern ends with a lone backslash: {pattern!r}")
    return text[index + 1], index + 2


def _parse_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Parse a ``[...]`` class beginning at ``start``; return regex and next index."""
    n = len(segment)
    index = start + 1
    negate = False
    if index < n and segment[index] == "!":
        negate = True
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= n:
            raise GlobError(f"unclosed '[' in pattern: {pattern!r}")
        if segment[index] == "]" and not first:
            index += 1
            break
        first = False
        low, index = _read_char(segment, index, pattern)
        if index + 1 < n and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _read_char(segment, index + 1, pattern)
            if high < low:
                raise GlobError(f"reversed range in pattern: {pattern!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    prefix = "^" if negate else ""
    return "[" + prefix + "".join(items) + "]", index


def _compile_segment(segment: str, pattern: str) -> _Segment:
    parts: list[str] = []
    explicit_dot = False
    index = 0
    n = len(segment)
    while index < n:
        char = segment[index]
        if char == "*":
            parts.append("[^/]*")
            index += 1
        elif char == "?":
            parts.append("[^/]")
            index += 1
        elif char == "[":
            regex, index = _parse_bracket(segment, index, pattern)
            parts.append(regex)
        else:
            literal, index = _read_char(segment, index, pattern)
            if not parts and literal == ".":
                explicit_dot = True
            parts.append(re.escape(literal))
    return _Segment(re.compile("".join(parts)), explicit_dot)


@lru_cache(maxsize=512)
def _compile_pattern(pattern: str) -> tuple[str | _Segment, ...]:
    """Validate and compile a pattern; ``**`` segments stay as plain strings."""
    compiled: list[str | _Segment] = []
    for segment in _split_segments(pattern, "pattern"):
        if segment == _RECURSIVE:
            compiled.append(_RECURSIVE)
        else:
            compiled.append(_compile_segment(segment, pattern))
    return tuple(compiled)


def _segment_matches(segment: _Segment, name: str) -> bool:
    if name.startswith(".") and not segment.explicit_dot:
        return False
    return segment.regex.fullmatch(name) is not None


def _match_compiled(compiled: tuple[str | _Segment, ...], names: Sequence[str]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def walk(p: int, s: int) -> bool:
        key = (p, s)
        if key in memo:
            return memo[key]
        if p == len(compiled):
            result = s == len(names)
        elif compiled[p] == _RECURSIVE:
            result = False
            k = s
            while True:
                if walk(p + 1, k):
                    result = True
                    break
                if k >= len(names) or names[k].startswith("."):
                    break
                k += 1
        elif s == len(names):
            result = False
        else:
            segment = compiled[p]
            assert isinstance(segment, _Segment)
            result = _segment_matches(segment, names[s]) and walk(p + 1, s + 1)
        memo[key] = result
        return result

    return walk(0, 0)


def match_path(pattern: str, path: str) -> bool:
    """Return True when the glob ``pattern`` matches the relative ``path``.

    Both arguments are validated first.  A leading ``!`` is not special here;
    use :func:`parse_rule` for negated rules.
    """
    if type(pattern) is not str:
        raise TypeError(f"pattern must be a str, not {type(pattern).__name__}")
    compiled = _compile_pattern(_check_text(pattern, "pattern"))
    names = _split_segments(validate_path(path), "path")
    return _match_compiled(compiled, names)


@dataclass(frozen=True)
class GlobRule:
    """One rule: a validated glob ``pattern`` and whether it negates."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise TypeError(f"pattern must be a str, not {type(self.pattern).__name__}")
        if type(self.negated) is not bool:
            raise TypeError(f"negated must be a bool, not {type(self.negated).__name__}")
        _compile_pattern(_check_text(self.pattern, "pattern"))

    def matches(self, path: str) -> bool:
        """Return True when this rule's pattern matches ``path``."""
        return match_path(self.pattern, path)


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if type(text) is not str:
        raise TypeError(f"rule must be a str, not {type(text).__name__}")
    if text.startswith(_NEGATION):
        return GlobRule(text[len(_NEGATION):], negated=True)
    return GlobRule(text, negated=False)


def parse_rules(texts: object) -> tuple[GlobRule, ...]:
    """Parse a sequence of rule strings, preserving order."""
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Iterable):
        raise TypeError("rules must be a sequence of str")
    return tuple(parse_rule(text) for text in texts)


def select_paths(
    paths: Iterable[str],
    rules: Iterable[str | GlobRule],
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    Every path and rule is validated before any matching happens.  Each path
    starts unselected; each matching rule sets it to selected (positive rule)
    or unselected (negated rule), so the last matching rule wins.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str")
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of str or GlobRule")

    checked_paths = [validate_path(path) for path in paths]
    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            parsed.append(rule)
        else:
            parsed.append(parse_rule(rule))

    selected: list[str] = []
    for path in sorted(set(checked_paths)):
        keep = False
        for rule in parsed:
            if rule.matches(path):
                keep = not rule.negated
        if keep:
            selected.append(path)
    return tuple(selected)
