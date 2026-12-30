"""POSIX glob matching for relative repository paths (variant d30a-162).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters and ``?`` matches exactly one, never
  crossing ``/``;
* ``[abc]``, ``[a-z]`` and ``[!a-z]`` (or ``[^a-z]``) match one character
  from (or not from) a set; a ``]`` placed first is literal;
* ``\\x`` matches the character ``x`` literally;
* a segment that is exactly ``**`` matches zero or more whole segments.

As in POSIX ``glob``, a leading ``.`` in a path segment is only matched by a
literal ``.`` in the pattern: wildcards, bracket expressions and ``**`` skip
hidden names.

A rule prefixed with ``!`` is a negation.  :func:`select_paths` applies rules
in order and the last rule that matches a path decides whether it is
selected, like ``.gitignore``.  Results are de-duplicated and sorted by path
segments so ``a/b`` sorts before ``a-b``.

Patterns and paths must be relative POSIX paths: absolute paths, ``.`` and
``..`` segments, empty segments, NUL and other control characters are
rejected with :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache

__all__ = [
    "GlobError",
    "GlobRule",
    "is_selected",
    "parse_rules",
    "select_paths",
    "validate_path",
]

_GLOBSTAR = "**"
_NEGATION = "!"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class _Segment:
    regex: re.Pattern[str]
    explicit_dot: bool

    def matches(self, name: str) -> bool:
        if name.startswith(".") and not self.explicit_dot:
            return False
        return self.regex.fullmatch(name) is not None


@dataclass(frozen=True)
class GlobRule:
    """One glob pattern; ``negated`` rules deselect the paths they match.

    ``pattern`` never includes the ``!`` prefix; use :meth:`parse` to build a
    rule from its textual form.  Invalid patterns raise :class:`GlobError`.
    """

    pattern: str
    negated: bool = False
    _segments: tuple[_Segment | None, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        parts = _split(self.pattern, "pattern")
        object.__setattr__(
            self, "_segments", tuple(_compile_segment(part, self.pattern) for part in parts)
        )

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``text``; a leading ``!`` makes a negated rule."""
        if not isinstance(text, str):
            raise GlobError(f"rule must be a string, got {type(text).__name__}")
        if not text.startswith(_NEGATION):
            return cls(text)
        body = text[len(_NEGATION):]
        if not body:
            raise GlobError("negated rule '!' has no pattern")
        if body.startswith(_NEGATION):
            raise GlobError(f"double negation in rule {text!r}; escape a literal '!' as '\\!'")
        return cls(body, negated=True)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return _match_segments(self._segments, _split(path, "path"))


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a valid relative POSIX path."""
    _split(path, "path")
    return path


def parse_rules(patterns: Sequence[str]) -> tuple[GlobRule, ...]:
    """Parse rule strings in order, keeping duplicates and their positions."""
    return tuple(GlobRule.parse(text) for text in _as_sequence(patterns, "patterns"))


def is_selected(path: str, rules: Sequence[GlobRule]) -> bool:
    """Return whether the last rule matching ``path`` is not negated."""
    rules = _as_sequence(rules, "rules")
    for rule in rules:
        if not isinstance(rule, GlobRule):
            raise GlobError(f"rules must contain GlobRule objects, got {type(rule).__name__}")
    validate_path(path)
    for rule in reversed(rules):
        if rule.matches(path):
            return not rule.negated
    return False


def select_paths(paths: Iterable[str], patterns: Sequence[str]) -> tuple[str, ...]:
    """Return the distinct ``paths`` selected by ``patterns``, sorted by segment.

    Every path is validated before any matching, so one malformed path
    rejects the whole call.
    """
    rules = parse_rules(patterns)
    candidates = {validate_path(path) for path in _as_sequence(paths, "paths")}
    selected = (path for path in candidates if is_selected(path, rules))
    return tuple(sorted(selected, key=lambda path: path.split("/")))


def _as_sequence(values: Iterable[object], label: str) -> tuple:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{label} must be a sequence of strings, not a single string")
    try:
        return tuple(values)
    except TypeError:
        raise GlobError(f"{label} must be an iterable, got {type(values).__name__}") from None


def _split(value: str, label: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} {value!r} contains control characters")
    if value.startswith("/"):
        raise GlobError(f"{label} {value!r} must be relative")
    parts = tuple(value.split("/"))
    for part in parts:
        if not part:
            raise GlobError(f"{label} {value!r} has an empty segment")
        if part == "..":
            raise GlobError(f"{label} {value!r} traverses outside the root")
        if part == ".":
            raise GlobError(f"{label} {value!r} has a '.' segment")
    return parts


def _compile_segment(segment: str, pattern: str) -> _Segment | None:
    if segment == _GLOBSTAR:
        return None
    if _GLOBSTAR in segment:
        raise GlobError(f"pattern {pattern!r}: '**' must be a whole segment")
    out: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "\\":
            if i + 1 == len(segment):
                raise GlobError(f"pattern {pattern!r}: trailing backslash in segment")
            out.append(re.escape(segment[i + 1]))
            i += 2
        elif char == "*":
            out.append(".*")
            i += 1
        elif char == "?":
            out.append(".")
            i += 1
        elif char == "[":
            regex, i = _compile_bracket(segment, i, pattern)
            out.append(regex)
        else:
            out.append(re.escape(char))
            i += 1
    explicit_dot = segment.startswith((".", "\\."))
    return _Segment(re.compile("".join(out), re.DOTALL), explicit_dot)


def _compile_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Compile the bracket expression at ``segment[start]``; return regex and end."""
    i = start + 1
    negate = i < len(segment) and segment[i] in "!^"
    if negate:
        i += 1
    items: list[str] = []
    first = True
    while i < len(segment) and (segment[i] != "]" or first):
        if segment.startswith("[:", i):
            raise GlobError(f"pattern {pattern!r}: POSIX character classes are not supported")
        low = segment[i]
        if i + 2 < len(segment) and segment[i + 1] == "-" and segment[i + 2] != "]":
            high = segment[i + 2]
            if low > high:
                raise GlobError(f"pattern {pattern!r}: reversed range {low}-{high}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            i += 3
        else:
            items.append(re.escape(low))
            i += 1
        first = False
    if i >= len(segment):
        raise GlobError(f"pattern {pattern!r}: unterminated '['")
    return f"[{'^' if negate else ''}{''.join(items)}]", i + 1


def _match_segments(segments: tuple[_Segment | None, ...], names: tuple[str, ...]) -> bool:
    @cache
    def step(i: int, j: int) -> bool:
        if i == len(segments):
            return j == len(names)
        segment = segments[i]
        if segment is None:
            if step(i + 1, j):
                return True
            return j < len(names) and not names[j].startswith(".") and step(i, j + 1)
        return j < len(names) and segment.matches(names[j]) and step(i + 1, j + 1)

    return step(0, 0)
