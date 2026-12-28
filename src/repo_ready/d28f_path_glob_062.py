"""POSIX-style glob matching for repository-relative paths (variant d28f-062).

Patterns are matched one ``/``-separated segment at a time: ``*`` matches any
run of characters, ``?`` matches one character and ``[...]`` matches one
character from a class (``[!...]`` or ``[^...]`` negates it); none of them
ever match ``/``.  A segment that is exactly ``**`` matches zero or more whole
segments, so ``src/**`` matches ``src`` itself and everything below it.  A
backslash escapes the next character.  Wildcards also match a leading ``.``.

:func:`select_paths` applies an ordered list of rules: a rule prefixed with
``!`` is a negation, and the last rule that matches a path decides whether it
is selected.  Paths and patterns that are absolute or contain ``..`` segments
are rejected with :class:`PathTraversalError`.  Results are de-duplicated and
sorted segment by segment, so the output never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"


class PathGlobError(ValueError):
    """Raised for malformed paths, patterns or rule lists."""


class PathTraversalError(PathGlobError):
    """Raised when a path or pattern is absolute or escapes via ``..``."""


def _split_segments(value: str, label: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise PathGlobError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{label} must be a non-empty string")
    if "\0" in value:
        raise PathGlobError(f"{label} {value!r} contains a NUL byte")
    if value.startswith("/"):
        raise PathTraversalError(f"{label} {value!r} must be relative, not absolute")
    segments = tuple(part for part in value.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathTraversalError(f"{label} {value!r} must not contain '..' segments")
    if not segments:
        raise PathGlobError(f"{label} {value!r} does not name anything")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a clean relative POSIX path.

    Empty and ``.`` segments are dropped; backslashes, NUL bytes, absolute
    paths and ``..`` segments are rejected.
    """
    if isinstance(path, str) and "\\" in path:
        raise PathGlobError(f"path {path!r} must use '/' separators, not '\\'")
    return "/".join(_split_segments(path, "path"))


def _iter_strings(values: Iterable[str], label: str) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise PathGlobError(f"{label} must be an iterable of strings, not a single string")
    try:
        return list(values)
    except TypeError:
        raise PathGlobError(f"{label} must be an iterable of strings") from None


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Normalize, de-duplicate and sort ``paths`` segment by segment.

    Comparing segments rather than whole strings keeps ``a/b`` before ``a-b``.
    """
    normalized = {normalize_path(path) for path in _iter_strings(paths, "paths")}
    return tuple(sorted(normalized, key=lambda path: path.split("/")))


def _translate_class(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` class opening at ``start``; return (regex, next index)."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    body: list[str] = []
    first = True
    while index < len(segment) and (first or segment[index] != "]"):
        char = segment[index]
        if char == "\\":
            index += 1
            if index == len(segment):
                raise PathGlobError(f"pattern {pattern!r} ends with a dangling '\\'")
            char = segment[index]
        body.append(char if char == "-" else re.escape(char))
        first = False
        index += 1
    if index == len(segment):
        raise PathGlobError(f"pattern {pattern!r} has an unterminated '['")
    caret = "^" if negated else ""
    # The lookahead keeps ranges such as ``[--0]`` from ever matching '/'.
    return f"(?!/)[{caret}{''.join(body)}]", index + 1


def _translate_segment(segment: str, pattern: str) -> str:
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            regex, index = _translate_class(segment, index, pattern)
            out.append(regex)
            continue
        elif char == "\\":
            index += 1
            if index == len(segment):
                raise PathGlobError(f"pattern {pattern!r} ends with a dangling '\\'")
            out.append(re.escape(segment[index]))
        else:
            out.append(re.escape(char))
        index += 1
    return "".join(out)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile ``pattern`` to a regex matched against ``"/" + normalized_path``."""
    segments = _split_segments(pattern, "pattern")
    parts: list[str] = []
    previous: str | None = None
    for segment in segments:
        if segment == _RECURSIVE:
            if previous != _RECURSIVE:
                parts.append("(?:/[^/]+)*")
        else:
            parts.append("/" + _translate_segment(segment, pattern))
        previous = segment
    try:
        return re.compile("".join(parts), re.DOTALL)
    except re.error as exc:
        raise PathGlobError(f"pattern {pattern!r} is invalid: {exc}") from None


@dataclass(frozen=True)
class GlobRule:
    """One ordered selection rule; ``negated`` rules deselect matching paths."""

    pattern: str
    negated: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``"pattern"`` or ``"!pattern"``; use ``"\\!"`` for a literal ``!``."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether the normalized ``path`` matches this rule's pattern."""
        return self._regex.fullmatch("/" + normalize_path(path)) is not None


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern``."""
    return GlobRule(pattern).matches(path)


def select_paths(paths: Iterable[str], rules: Iterable[str | GlobRule]) -> tuple[str, ...]:
    """Return the sorted paths selected by ``rules``; the last matching rule wins."""
    parsed = tuple(
        rule if isinstance(rule, GlobRule) else GlobRule.parse(rule)
        for rule in _iter_strings(rules, "rules")
    )
    selected = []
    for path in sort_paths(paths):
        decision = False
        for rule in parsed:
            if rule.matches(path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)
