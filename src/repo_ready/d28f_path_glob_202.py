"""POSIX glob matching for relative repository paths (variant d28f-202).

Patterns are matched one ``/``-separated segment at a time: ``*`` matches any
run of characters, ``?`` matches one character and ``[...]`` matches one
character from a set (``[!...]`` or ``[^...]`` negates it, ``a-z`` is a
range).  None of them cross ``/``.  A segment that is exactly ``**`` matches
zero or more whole segments.  Following POSIX, a leading ``.`` in a name is
only matched by a pattern segment that itself starts with a literal ``.``, and
``**`` never descends into such hidden segments.

:func:`match_paths` applies an ordered list of rules in gitignore style: a
rule written as ``!pattern`` is a negation, and the last rule matching a path
decides whether it is selected.  Paths and patterns must be relative POSIX
paths; absolute paths, ``..`` traversal, backslashes and NUL bytes raise
:class:`GlobError`.  Results are de-duplicated and sorted segment by segment,
so the output never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A single glob pattern, optionally negated.

    ``pattern`` is normalized at construction time (``./`` segments, repeated
    and trailing slashes are dropped); invalid patterns raise :class:`GlobError`.
    """

    pattern: str
    negated: bool = False
    _segments: tuple[re.Pattern[str] | None, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        pattern = _normalize(self.pattern, "pattern")
        object.__setattr__(self, "pattern", pattern)
        object.__setattr__(
            self, "_segments", tuple(_compile_segment(s) for s in pattern.split("/"))
        )

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Build a rule from ``text``, treating a leading ``!`` as negation."""
        if not isinstance(text, str):
            raise GlobError(f"pattern must be a string, got {type(text).__name__}")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern, ignoring ``negated``."""
        return _match_segments(self._segments, tuple(normalize_path(path).split("/")))


def normalize_path(path: str) -> str:
    """Return ``path`` as a canonical relative POSIX path or raise :class:`GlobError`."""
    return _normalize(path, "path")


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single (possibly negated) ``pattern``."""
    return bool(match_paths([path], [pattern]))


def match_paths(
    paths: Iterable[str], rules: Iterable[str | GlobRule]
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    Rules are applied in order and the last one matching a path wins: a plain
    rule selects it, a negated rule deselects it.  Paths matched by no rule
    are not selected, so an empty rule list selects nothing.
    """
    compiled = tuple(_coerce_rule(rule) for rule in _as_sequence(rules, "rules"))
    normalized = {normalize_path(path) for path in _as_sequence(paths, "paths")}
    selected = []
    for path in normalized:
        parts = tuple(path.split("/"))
        verdict = False
        for rule in compiled:
            if _match_segments(rule._segments, parts):
                verdict = not rule.negated
        if verdict:
            selected.append(path)
    return tuple(sorted(selected, key=_sort_key))


def _sort_key(path: str) -> tuple[str, ...]:
    return tuple(path.split("/"))


def _as_sequence(values: object, label: str) -> tuple[object, ...]:
    if isinstance(values, (str, bytes)):
        raise GlobError(f"{label} must be an iterable of entries, not a single string")
    try:
        return tuple(values)  # type: ignore[call-overload]
    except TypeError:
        raise GlobError(f"{label} must be an iterable of entries") from None


def _coerce_rule(rule: object) -> GlobRule:
    if isinstance(rule, GlobRule):
        return rule
    if isinstance(rule, str):
        return GlobRule.parse(rule)
    raise GlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")


def _normalize(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise GlobError(f"{label} must not contain NUL bytes")
    if "\\" in value:
        raise GlobError(f"{label} {value!r} must use '/' separators")
    if value.startswith("/"):
        raise GlobError(f"{label} {value!r} must be relative")
    segments = [s for s in value.split("/") if s not in ("", ".")]
    if ".." in segments:
        raise GlobError(f"{label} {value!r} must not contain '..' traversal")
    if not segments:
        raise GlobError(f"{label} {value!r} is empty")
    return "/".join(segments)


def _compile_segment(segment: str) -> re.Pattern[str] | None:
    """Compile one pattern segment; ``None`` stands for a ``**`` segment."""
    if segment == _RECURSIVE:
        return None
    if _RECURSIVE in segment:
        raise GlobError(f"'**' must be a whole path segment, got {segment!r}")
    out: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            out.append(".*")
        elif char == "?":
            out.append(".")
        elif char == "[":
            body, i = _read_bracket(segment, i)
            out.append(body)
            continue
        else:
            out.append(re.escape(char))
        i += 1
    return re.compile("".join(out), re.DOTALL)


def _read_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the ``[...]`` set at ``start``; return regex and next index."""
    i = start + 1
    negate = i < len(segment) and segment[i] in "!^"
    if negate:
        i += 1
    body_start = i
    if i < len(segment) and segment[i] == "]":
        i += 1  # a leading ']' is a literal member
    while i < len(segment) and segment[i] != "]":
        i += 1
    if i >= len(segment):
        raise GlobError(f"unterminated '[' in pattern segment {segment!r}")
    body = segment[body_start:i]
    items: list[str] = []
    k = 0
    while k < len(body):
        if k + 2 < len(body) and body[k + 1] == "-":
            low, high = body[k], body[k + 2]
            if low > high:
                raise GlobError(f"invalid range {low}-{high} in {segment!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            k += 3
        else:
            items.append(re.escape(body[k]))
            k += 1
    return f"[{'^' if negate else ''}{''.join(items)}]", i + 1


def _match_name(segment: re.Pattern[str], name: str) -> bool:
    if name.startswith(".") and not segment.pattern.startswith(re.escape(".")):
        return False
    return segment.fullmatch(name) is not None


def _match_segments(
    pattern: tuple[re.Pattern[str] | None, ...], parts: tuple[str, ...]
) -> bool:
    """Match path ``parts`` against compiled ``pattern`` segments.

    Tracks every pattern index reachable after consuming each path segment,
    so ``**`` is handled without backtracking.
    """

    def expand(states: set[int]) -> set[int]:
        expanded = set(states)
        for index in range(len(pattern)):
            if index in expanded and pattern[index] is None:
                expanded.add(index + 1)
        return expanded

    states = expand({0})
    for part in parts:
        following: set[int] = set()
        for index in states:
            if index == len(pattern):
                continue
            segment = pattern[index]
            if segment is None:
                if not part.startswith("."):
                    following.add(index)
            elif _match_name(segment, part):
                following.add(index + 1)
        if not following:
            return False
        states = expand(following)
    return len(pattern) in states
