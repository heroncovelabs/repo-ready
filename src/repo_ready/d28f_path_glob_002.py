"""POSIX-style glob matching for relative repository paths (variant d28f-002).

Public API:

- ``compile_glob(pattern)`` parses one pattern into a ``GlobRule``.
- ``GlobRule.matches(path)`` tells whether a single validated path matches it.
- ``path_glob(patterns, paths)`` applies an ordered list of rules to a list of
  paths and returns the matching paths as a sorted tuple.

Pattern syntax (``/`` separates segments, matching never crosses ``/``):

- ``*`` matches any run of characters inside one segment (possibly empty).
- ``?`` matches exactly one character inside one segment.
- ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it; ``a-z`` denotes a range.  ``/`` is never matched by a set.
- ``**`` as a whole segment matches zero or more whole path segments.  When it
  is the last segment it must match at least one segment.  Inside a longer
  segment ``**`` behaves like ``*``.
- ``\\x`` matches the character ``x`` literally.
- A leading ``!`` negates the rule; ``\\!`` is a literal ``!``.

Rules are evaluated in order and the last matching rule decides: a path is
returned only when its last matching rule is not negated.

Paths must be relative POSIX paths: no leading ``/``, no empty segments (so no
trailing ``/`` or ``//``), no ``.`` or ``..`` segments (traversal is rejected),
no NUL characters.  Invalid patterns, paths and argument types raise
``GlobError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "MAX_LENGTH",
    "GlobError",
    "GlobRule",
    "compile_glob",
    "path_glob",
    "validate_path",
]

MAX_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

_GLOBSTAR = "**"

# Token kinds inside a compiled segment.
_LIT = "lit"  # ("lit", char)
_ONE = "one"  # ("one", None): exactly one character
_STAR = "star"  # ("star", None): any run of characters
_SET = "set"  # ("set", (negated, ((lo, hi), ...)))

Token = tuple[str, object]


class GlobError(ValueError):
    """Raised for malformed patterns, unsafe paths, or wrongly typed arguments."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled pattern.

    ``segments`` holds one token tuple per ``/``-separated pattern segment.  A
    segment that is exactly ``**`` is stored as the empty tuple ``()`` and its
    index is listed in ``globstars``.
    """

    pattern: str
    negated: bool
    segments: tuple[tuple[Token, ...], ...]
    globstars: frozenset[int]

    def matches(self, path: str) -> bool:
        """Return True when the validated relative ``path`` matches this pattern.

        Negation is not applied here; see ``path_glob`` for rule ordering.
        """
        parts = tuple(validate_path(path).split("/"))
        return _match(self, parts)


def _check_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise GlobError(f"{name} must be a str, got {type(value).__name__}")
    if len(value) > MAX_LENGTH:
        raise GlobError(f"{name} exceeds {MAX_LENGTH} characters")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path, else raise."""
    value = _check_str(path, "path")
    if not value:
        raise GlobError("path must not be empty")
    if "\x00" in value:
        raise GlobError("path must not contain NUL characters")
    if value.startswith("/"):
        raise GlobError("path must be relative, not absolute")
    for part in value.split("/"):
        if part == "":
            raise GlobError("path must not contain empty segments")
        if part in (".", ".."):
            raise GlobError("path must not contain '.' or '..' segments")
    return value


def _parse_set(pattern: str, i: int) -> tuple[Token, int]:
    """Parse a bracket expression whose ``[`` is at ``pattern[i]``."""
    n = len(pattern)
    j = i + 1
    negated = False
    if j < n and pattern[j] in "!^":
        negated = True
        j += 1
    items: list[tuple[str, str]] = []
    first = True
    while True:
        if j >= n:
            raise GlobError("unterminated '[' in pattern")
        ch = pattern[j]
        if ch == "]" and not first:
            j += 1
            break
        first = False
        if ch == "/":
            raise GlobError("'/' is not allowed inside '[...]'")
        if ch == "\\":
            if j + 1 >= n:
                raise GlobError("dangling escape in pattern")
            ch = pattern[j + 1]
            j += 2
        else:
            j += 1
        if j + 1 < n and pattern[j] == "-" and pattern[j + 1] != "]":
            hi = pattern[j + 1]
            if hi == "\\":
                if j + 2 >= n:
                    raise GlobError("dangling escape in pattern")
                hi = pattern[j + 2]
                j += 3
            else:
                j += 2
            if hi == "/":
                raise GlobError("'/' is not allowed inside '[...]'")
            if ord(hi) < ord(ch):
                raise GlobError("reversed range in '[...]'")
            items.append((ch, hi))
        else:
            items.append((ch, ch))
    if not items:
        raise GlobError("empty '[...]' in pattern")
    return (_SET, (negated, tuple(items))), j


def _parse_segment(text: str) -> tuple[Token, ...]:
    tokens: list[Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            if i + 1 >= n:
                raise GlobError("dangling escape in pattern")
            tokens.append((_LIT, text[i + 1]))
            i += 2
        elif ch == "*":
            # Collapse runs of '*' inside one segment into a single star.
            while i < n and text[i] == "*":
                i += 1
            tokens.append((_STAR, None))
        elif ch == "?":
            tokens.append((_ONE, None))
            i += 1
        elif ch == "[":
            token, i = _parse_set(text, i)
            tokens.append(token)
        else:
            tokens.append((_LIT, ch))
            i += 1
    return tuple(tokens)


def compile_glob(pattern: object) -> GlobRule:
    """Parse one pattern string into a ``GlobRule``; raise ``GlobError`` if malformed."""
    text = _check_str(pattern, "pattern")
    if not text:
        raise GlobError("pattern must not be empty")
    negated = False
    body = text
    if text.startswith("!"):
        negated = True
        body = text[1:]
        if not body:
            raise GlobError("negated pattern must not be empty")
    if body.startswith("/"):
        raise GlobError("pattern must be relative, not absolute")

    segments: list[tuple[Token, ...]] = []
    globstars: set[int] = set()
    raw_parts = _split_pattern(body)
    for index, raw in enumerate(raw_parts):
        if raw == "":
            raise GlobError("pattern must not contain empty segments")
        if raw in (".", ".."):
            raise GlobError("pattern must not contain '.' or '..' segments")
        if raw == _GLOBSTAR:
            globstars.add(index)
            segments.append(())
        else:
            segments.append(_parse_segment(raw))
    return GlobRule(
        pattern=text,
        negated=negated,
        segments=tuple(segments),
        globstars=frozenset(globstars),
    )


def _split_pattern(body: str) -> list[str]:
    """Split on unescaped, unbracketed '/' characters."""
    parts: list[str] = []
    current: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "\\":
            if i + 1 >= n:
                raise GlobError("dangling escape in pattern")
            current.append(body[i : i + 2])
            i += 2
            continue
        if ch == "[":
            _, end = _parse_set(body, i)
            current.append(body[i:end])
            i = end
            continue
        if ch == "/":
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    parts.append("".join(current))
    return parts


def _segment_matches(tokens: tuple[Token, ...], name: str) -> bool:
    """Match one path segment against one token tuple."""
    m = len(tokens)
    k = len(name)

    @lru_cache(maxsize=None)
    def go(ti: int, ni: int) -> bool:
        if ti == m:
            return ni == k
        kind, arg = tokens[ti]
        if kind == _STAR:
            return go(ti + 1, ni) or (ni < k and go(ti, ni + 1))
        if ni >= k:
            return False
        ch = name[ni]
        if kind == _LIT:
            return ch == arg and go(ti + 1, ni + 1)
        if kind == _ONE:
            return go(ti + 1, ni + 1)
        negated, ranges = arg  # type: ignore[misc]
        inside = any(lo <= ch <= hi for lo, hi in ranges)
        return inside != negated and go(ti + 1, ni + 1)

    return go(0, 0)


def _match(rule: GlobRule, parts: tuple[str, ...]) -> bool:
    """Return True when the whole rule matches the whole ``parts`` tuple."""
    return _build_matcher(rule, parts)(0, 0)


def _build_matcher(rule: GlobRule, parts: tuple[str, ...]):
    """Return a memoised ``go(si, pi)`` deciding if segments[si:] match parts[pi:]."""
    segments = rule.segments
    last = len(segments)

    @lru_cache(maxsize=None)
    def go(si: int, pi: int) -> bool:
        if si == last:
            return pi == len(parts)
        if si in rule.globstars:
            if si == last - 1:
                # Trailing '**' must consume at least one segment.
                return pi < len(parts)
            if go(si + 1, pi):
                return True
            return pi < len(parts) and go(si, pi + 1)
        if pi >= len(parts):
            return False
        return _segment_matches(segments[si], parts[pi]) and go(si + 1, pi + 1)

    return go


def _check_sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise GlobError(f"{name} must be a list or tuple, got {type(value).__name__}")
    return value


def path_glob(patterns: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``patterns``.

    Every pattern and every path is validated before any matching happens, so a
    single malformed record raises ``GlobError`` even if it could not change the
    result.  Rules apply in order; the last matching rule decides.  With no
    patterns, or no paths, the result is the empty tuple.
    """
    pattern_items = _check_sequence(patterns, "patterns")
    path_items = _check_sequence(paths, "paths")
    rules = [compile_glob(p) for p in pattern_items]
    checked = sorted({validate_path(p) for p in path_items})

    selected: list[str] = []
    for path in checked:
        parts = tuple(path.split("/"))
        included = False
        for rule in rules:
            if _match(rule, parts):
                included = not rule.negated
        if included:
            selected.append(path)
    return tuple(selected)
