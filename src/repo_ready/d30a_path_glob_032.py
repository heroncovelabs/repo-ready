"""POSIX-style path glob matching with ``**``, negation rules and traversal rejection.

Patterns and paths are relative and ``/``-separated. Within one segment:

- ``*`` matches any run of characters and ``?`` exactly one;
- ``[...]`` is a bracket expression with ranges (``a-z``) and ``!`` or ``^``
  negation; a ``]`` right after the opening (and optional negation) is literal,
  as is a ``-`` at either end;
- ``\\`` escapes the next character;
- as in POSIX, a leading ``.`` is only matched by a literal ``.``.

A segment that is exactly ``**`` matches zero or more whole segments, none of
which may start with ``.``; ``**`` inside a longer segment is rejected. POSIX
character classes (``[[:alpha:]]``) are not supported and are rejected.

A rule is a pattern optionally prefixed by ``!``. :func:`filter_paths` applies
rules with *last match wins* semantics: a path is selected when the last rule
it matches is not negated. Results are deduplicated and sorted segment by
segment (see :func:`sort_paths`), so ``a/b`` sorts before ``a-b``.

Every malformed value raises :class:`GlobError`: non-strings, empty, absolute
or ``..``-traversing paths and patterns, empty or ``.`` segments, control
characters, and (in paths) ``\\`` separators.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache

_GLOBSTAR = "**"
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class GlobError(ValueError):
    """Raised for a malformed pattern, rule, or path."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled rule; ``pattern`` is the source without the ``!`` prefix."""

    pattern: str
    negated: bool = False
    # One regex per pattern segment, or ``None`` for a ``**`` segment.
    _segments: tuple[re.Pattern[str] | None, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if type(self.negated) is not bool:
            raise GlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        object.__setattr__(self, "_segments", _compile(self.pattern))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches ``path`` (ignoring ``negated``)."""
        return _match_segments(self._segments, _split_path(path))


def parse_rule(text: str) -> GlobRule:
    """Parse ``pattern`` or ``!pattern`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    if not text.startswith("!"):
        return GlobRule(text)
    pattern = text[1:]
    if pattern.startswith("!"):
        raise GlobError(f"rule {text!r} is negated more than once")
    return GlobRule(pattern, negated=True)


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches ``path``; ``!`` here is literal."""
    return GlobRule(pattern).matches(path)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged, or raise :class:`GlobError` if it is malformed."""
    _split_path(path)
    return path


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, deduplicate, and sort ``paths`` segment by segment."""
    unique = {validate_path(path) for path in _items(paths, "paths")}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def filter_paths(
    rules: Sequence[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the ``paths`` selected by ``rules``, deduplicated and sorted."""
    compiled = [
        rule if isinstance(rule, GlobRule) else parse_rule(rule)
        for rule in _items(rules, "rules")
    ]
    selected: list[str] = []
    for path in _items(paths, "paths"):
        parts = _split_path(path)
        for rule in reversed(compiled):
            if _match_segments(rule._segments, parts):
                if not rule.negated:
                    selected.append(path)
                break
    return sort_paths(selected)


def _items(value: object, name: str) -> list[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise GlobError(f"{name} must be an iterable of values, got {type(value).__name__}")
    return list(value)


def _split_path(path: object) -> tuple[str, ...]:
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    if "\\" in path:
        raise GlobError(f"path {path!r} must use '/' separators")
    return tuple(_split(path, "path"))


def _split(text: str, kind: str) -> list[str]:
    if not text:
        raise GlobError(f"{kind} must not be empty")
    if _CONTROL_RE.search(text):
        raise GlobError(f"{kind} {text!r} contains a control character")
    if text.startswith("/"):
        raise GlobError(f"{kind} {text!r} must be relative")
    segments = text.split("/")
    for segment in segments:
        if segment == "..":
            raise GlobError(f"{kind} {text!r} must not traverse with '..'")
        if segment in ("", "."):
            raise GlobError(f"{kind} {text!r} has an empty or '.' segment")
    return segments


def _compile(pattern: object) -> tuple[re.Pattern[str] | None, ...]:
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    return tuple(
        None if segment == _GLOBSTAR else _compile_segment(segment, pattern)
        for segment in _split(pattern, "pattern")
    )


def _compile_segment(segment: str, pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "\\":
            if i + 1 == len(segment):
                raise GlobError(f"pattern {pattern!r} has a dangling '\\'")
            out.append(re.escape(segment[i + 1]))
            i += 2
        elif char == "*":
            if segment.startswith("*", i + 1):
                raise GlobError(f"pattern {pattern!r} uses '**' inside a segment")
            out.append("[^/]*")
            i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[":
            bracket, i = _compile_bracket(segment, i + 1, pattern)
            out.append(bracket)
        else:
            out.append(re.escape(char))
            i += 1
    if segment[0] in "*?[":
        out.insert(0, r"(?!\.)")
    return re.compile("".join(out))


def _compile_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket body at ``start``; return the regex and the next index."""
    i = start
    negate = segment[i : i + 1] in ("!", "^")
    if negate:
        i += 1
    tokens: list[str | None] = []  # ``None`` marks an unescaped ``-``
    while True:
        if i >= len(segment):
            raise GlobError(f"pattern {pattern!r} has an unterminated '['")
        char = segment[i]
        if char == "]" and tokens:
            break
        if char == "\\":
            if i + 1 == len(segment):
                raise GlobError(f"pattern {pattern!r} has a dangling '\\'")
            tokens.append(segment[i + 1])
            i += 2
            continue
        if char == "[" and segment[i + 1 : i + 2] in (":", ".", "="):
            raise GlobError(f"pattern {pattern!r} uses an unsupported POSIX class")
        tokens.append(None if char == "-" else char)
        i += 1

    items: list[str] = []
    k = 0
    while k < len(tokens):
        low = tokens[k] or "-"
        if k + 2 < len(tokens) and tokens[k + 1] is None:
            high = tokens[k + 2] or "-"
            if low > high:
                raise GlobError(f"pattern {pattern!r} has a reversed range {low}-{high}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
            k += 3
        else:
            items.append(re.escape(low))
            k += 1
    return f"[{'^' if negate else ''}{''.join(items)}]", i + 1


def _match_segments(
    segments: tuple[re.Pattern[str] | None, ...], parts: tuple[str, ...]
) -> bool:
    @cache
    def step(i: int, j: int) -> bool:
        if i == len(segments):
            return j == len(parts)
        segment = segments[i]
        if segment is None:
            if step(i + 1, j):
                return True
            return j < len(parts) and not parts[j].startswith(".") and step(i, j + 1)
        return j < len(parts) and segment.fullmatch(parts[j]) is not None and step(i + 1, j + 1)

    return step(0, 0)
