"""POSIX-style glob matching for repository-relative paths (variant d28f-182).

Public API:

- ``compile_pattern(text)`` parses one pattern into a ``GlobRule``.
- ``match_path(pattern, path)`` reports whether one path matches one pattern.
- ``path_glob(patterns, paths)`` applies an ordered list of patterns to a list
  of paths and returns the sorted, de-duplicated matches.

Pattern syntax (segments are separated by ``/``):

- ``*`` matches any run of characters inside one segment (never ``/``).
- ``?`` matches exactly one character inside one segment.
- ``[abc]``, ``[a-z]``, ``[!abc]`` and ``[^abc]`` match one character from a set
  or range; ``]`` is literal when it is the first member; a reversed range is
  an error.
- ``**`` as a whole segment matches zero or more path segments.
- ``\\x`` matches the character ``x`` literally.
- A leading ``!`` negates a pattern. Rules are applied in order and the last
  rule that matches a path decides whether it is included, so a path is
  excluded unless the last matching rule is a positive one. ``\\!`` is a
  literal ``!``.
- As in POSIX glob, a leading ``.`` in a path segment must be matched by a
  literal ``.`` in the pattern; ``*``, ``?``, ``[...]`` and ``**`` never match
  hidden segments.

Patterns and paths are relative. Patterns and paths that are absolute, empty,
contain NUL, contain empty segments (``a//b`` or a trailing ``/``), or contain
``.`` or ``..`` segments are rejected with ``GlobError``, so a pattern cannot
reach outside the tree it is applied to. Wrong argument types raise
``TypeError``. Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = ["GlobError", "GlobRule", "compile_pattern", "match_path", "path_glob"]

_GLOBSTAR = "**"

# Token kinds inside a compiled segment.
_LIT = "lit"
_ANY = "any"  # '?'
_STAR = "star"  # '*'
_SET = "set"  # bracket expression: ("set", negated, ((lo, hi), ...))

Token = tuple[object, ...]


class GlobError(ValueError):
    """Raised when a pattern or path is malformed or escapes the tree."""


@dataclass(frozen=True)
class GlobRule:
    """One compiled pattern: its source text, negation flag and segments."""

    text: str
    negated: bool
    segments: tuple[object, ...]


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative, not absolute")
    for part in value.split("/"):
        if part == "":
            raise GlobError(f"{what} must not contain empty segments")
        if part in (".", ".."):
            raise GlobError(f"{what} must not contain '.' or '..' segments")
    return value


def _compile_segment(seg: str) -> tuple[Token, ...]:
    tokens: list[Token] = []
    i = 0
    n = len(seg)
    while i < n:
        c = seg[i]
        if c == "\\":
            if i + 1 >= n:
                raise GlobError("pattern ends with a dangling backslash")
            tokens.append((_LIT, seg[i + 1]))
            i += 2
        elif c == "*":
            if not (tokens and tokens[-1][0] == _STAR):
                tokens.append((_STAR,))
            i += 1
        elif c == "?":
            tokens.append((_ANY,))
            i += 1
        elif c == "[":
            token, i = _compile_set(seg, i + 1)
            tokens.append(token)
        else:
            tokens.append((_LIT, c))
            i += 1
    return tuple(tokens)


def _compile_set(seg: str, j: int) -> tuple[Token, int]:
    """Parse a bracket expression whose body starts at ``seg[j]``."""
    n = len(seg)
    negated = False
    if j < n and seg[j] in "!^":
        negated = True
        j += 1
    items: list[tuple[str, str]] = []
    first = True
    while True:
        if j >= n:
            raise GlobError("unclosed '[' in pattern")
        ch = seg[j]
        if ch == "]" and not first:
            break
        first = False
        if ch == "\\":
            j += 1
            if j >= n:
                raise GlobError("pattern ends with a dangling backslash")
            ch = seg[j]
        j += 1
        if j + 1 < n and seg[j] == "-" and seg[j + 1] != "]":
            hi = seg[j + 1]
            if hi == "\\":
                if j + 2 >= n:
                    raise GlobError("pattern ends with a dangling backslash")
                hi = seg[j + 2]
                j += 1
            if hi < ch:
                raise GlobError(f"reversed range '{ch}-{hi}' in pattern")
            items.append((ch, hi))
            j += 2
        else:
            items.append((ch, ch))
    return (_SET, negated, tuple(items)), j + 1


def _token_accepts(token: Token, ch: str) -> bool:
    kind = token[0]
    if kind == _LIT:
        return ch == token[1]
    if kind == _ANY:
        return True
    if kind == _SET:
        _, negated, items = token
        inside = any(lo <= ch <= hi for lo, hi in items)  # type: ignore[misc]
        return inside != negated
    raise AssertionError("star tokens are not single-character tokens")


def _segment_matches(tokens: tuple[Token, ...], name: str) -> bool:
    """Match one compiled segment against one path segment using an NFA."""
    if name.startswith(".") and not (tokens and tokens[0] == (_LIT, ".")):
        return False
    n = len(tokens)

    def closure(states: set[int]) -> set[int]:
        out = set(states)
        for i in states:
            while i < n and tokens[i][0] == _STAR:
                i += 1
                out.add(i)
        return out

    current = closure({0})
    for ch in name:
        nxt: set[int] = set()
        for i in current:
            if i >= n:
                continue
            if tokens[i][0] == _STAR:
                nxt.add(i)
            elif _token_accepts(tokens[i], ch):
                nxt.add(i + 1)
        current = closure(nxt)
        if not current:
            return False
    return n in current


def _compile_pattern_segments(text: str) -> tuple[object, ...]:
    return tuple(
        _GLOBSTAR if part == _GLOBSTAR else _compile_segment(part)
        for part in text.split("/")
    )


def compile_pattern(text: str) -> GlobRule:
    """Parse ``text`` (optionally prefixed with ``!``) into a ``GlobRule``."""
    if type(text) is not str:
        raise TypeError(f"pattern must be a str, not {type(text).__name__}")
    negated = text.startswith("!")
    body = text[1:] if negated else text
    if not body:
        raise GlobError("pattern must not be empty")
    _check_text(body, "pattern")
    return GlobRule(text=body, negated=negated, segments=_compile_pattern_segments(body))


def _make_matcher(
    segments: tuple[object, ...],
) -> Callable[[tuple[str, ...]], bool]:
    @lru_cache(maxsize=None)
    def match(pi: int, si: tuple[str, ...]) -> bool:
        if pi == len(segments):
            return not si
        head = segments[pi]
        if head == _GLOBSTAR:
            if match(pi + 1, si):
                return True
            return bool(si) and not si[0].startswith(".") and match(pi, si[1:])
        if not si:
            return False
        return _segment_matches(head, si[0]) and match(pi + 1, si[1:])  # type: ignore[arg-type]

    return lambda parts: match(0, parts)


def _split_path(path: object) -> tuple[str, ...]:
    return tuple(_check_text(path, "path").split("/"))


def match_path(pattern: str, path: str) -> bool:
    """Return True when ``path`` matches ``pattern``.

    A leading ``!`` is not allowed here; use ``path_glob`` for negation.
    """
    rule = compile_pattern(pattern)
    if rule.negated:
        raise GlobError("match_path does not accept negated patterns; use path_glob")
    return _make_matcher(rule.segments)(_split_path(path))


def path_glob(patterns: Sequence[str], paths: Sequence[str]) -> list[str]:
    """Return the sorted, unique ``paths`` selected by ordered ``patterns``.

    Every pattern and path is validated before any matching happens. Patterns
    apply in order with last-match-wins semantics; a path with no matching
    positive rule is excluded.
    """
    if not isinstance(patterns, (list, tuple)):
        raise TypeError("patterns must be a list or tuple of str")
    if not isinstance(paths, (list, tuple)):
        raise TypeError("paths must be a list or tuple of str")
    rules = [compile_pattern(p) for p in patterns]
    matchers = [_make_matcher(rule.segments) for rule in rules]
    candidates = {p: _split_path(p) for p in paths}
    selected: list[str] = []
    for path in sorted(candidates):
        parts = candidates[path]
        included = False
        for rule, matcher in zip(rules, matchers):
            if matcher(parts):
                included = not rule.negated
        if included:
            selected.append(path)
    return selected
