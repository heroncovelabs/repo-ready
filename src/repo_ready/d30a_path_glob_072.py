"""POSIX-style glob matching for repository-relative paths (variant d30a-072).

Patterns and paths use ``/`` as the separator.  Paths must be normalised and
relative: no leading ``/``, no empty, ``.`` or ``..`` segments, no backslash,
no control characters.  Patterns follow the same rules, except that a
pattern segment may use glob syntax:

* ``*`` matches any run of characters within one segment (never ``/``).
* ``?`` matches exactly one character within one segment.
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it and ``a-z`` denotes a range.  An unclosed bracket is an error.
* ``\\x`` matches the character ``x`` literally.
* A segment that is exactly ``**`` matches zero or more whole segments.
* As in POSIX, a leading ``.`` in a path segment must be matched by a literal
  ``.`` at the start of the pattern segment; ``*``, ``?`` and brackets never
  match it.  ``**`` does not descend into dot-named segments either.

A pattern prefixed with ``!`` is a negation rule.  :func:`resolve_matches`
applies rules in order and the last rule that matches a path decides whether
the path is kept (gitignore-style).  Results are sorted by path and contain
each path at most once, so the output is deterministic.

Only the standard library is used.  Wrong types raise :class:`TypeError`;
malformed values raise :class:`PathGlobError`, a :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Union

__all__ = [
    "GlobMatch",
    "GlobRule",
    "PathGlobError",
    "filter_paths",
    "match_path",
    "parse_rule",
    "resolve_matches",
    "validate_path",
]

_SEP = "/"
_RECURSIVE = "**"
_NEGATION_PREFIX = "!"
_BRACKET_NEGATIONS = frozenset("!^")


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern; ``negated`` marks an exclusion rule."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        _validate_pattern(self.pattern)


@dataclass(frozen=True)
class GlobMatch:
    """A kept path together with the index of the rule that decided it."""

    path: str
    rule_index: int


@dataclass(frozen=True)
class _Segment:
    regex: re.Pattern[str] | None  # None for ``**``
    recursive: bool
    dot_guard: bool  # first token is a wildcard, so a leading "." must not match


def _check_text(value: str, what: str) -> None:
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    for ch in value:
        if ch < " " or ch == "\x7f":
            raise PathGlobError(f"{what} contains a control character: {ch!r}")
    if "\\" in value and what != "pattern":
        raise PathGlobError(f"path must not contain a backslash: {value!r}")


def _validate_pattern(pattern: str) -> None:
    _check_text(pattern, "pattern")
    _compile_pattern(pattern)


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path.

    Raises :class:`TypeError` for non-``str`` values and :class:`PathGlobError`
    for absolute paths, traversal (``..``), ``.`` or empty segments, backslashes
    and control characters.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    _check_text(path, "path")
    if path.startswith(_SEP):
        raise PathGlobError(f"path must be relative: {path!r}")
    for seg in path.split(_SEP):
        if seg == "":
            raise PathGlobError(f"path has an empty segment: {path!r}")
        if seg == "..":
            raise PathGlobError(f"path traversal is not allowed: {path!r}")
        if seg == ".":
            raise PathGlobError(f"path has a '.' segment: {path!r}")
    return path


def _compile_bracket(seg: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression starting at ``seg[start] == '['``."""
    n = len(seg)
    j = start + 1
    negated = j < n and seg[j] in _BRACKET_NEGATIONS
    if negated:
        j += 1
    body_start = j
    if j < n and seg[j] == "]":  # a leading "]" is a literal member
        j += 1
    while j < n and seg[j] != "]":
        j += 2 if seg[j] == "\\" else 1
    if j >= n:
        raise PathGlobError(f"unclosed '[' in pattern segment: {seg!r}")
    body = seg[body_start:j]
    items: list[str] = []
    k = 0
    while k < len(body):
        ch = body[k]
        if ch == "\\":
            if k + 1 >= len(body):
                raise PathGlobError(f"trailing backslash in bracket: {seg!r}")
            items.append(re.escape(body[k + 1]))
            k += 2
        elif k + 2 < len(body) and body[k + 1] == "-":
            lo, hi = ch, body[k + 2]
            if lo > hi:
                raise PathGlobError(f"reversed range {lo}-{hi} in pattern: {seg!r}")
            items.append(f"{re.escape(lo)}-{re.escape(hi)}")
            k += 3
        else:
            items.append(re.escape(ch))
            k += 1
    if not items:
        raise PathGlobError(f"empty bracket expression in pattern segment: {seg!r}")
    prefix = "^" if negated else ""
    return f"[{prefix}{''.join(items)}]", j + 1


def _compile_segment(seg: str) -> _Segment:
    if seg == _RECURSIVE:
        return _Segment(regex=None, recursive=True, dot_guard=False)
    parts: list[str] = []
    dot_guard = False
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        wild = False
        if ch == "*":
            parts.append("[^/]*")
            wild = True
            i += 1
        elif ch == "?":
            parts.append("[^/]")
            wild = True
            i += 1
        elif ch == "[":
            token, i = _compile_bracket(seg, i)
            parts.append(token)
            wild = True
        elif ch == "\\":
            if i + 1 >= n:
                raise PathGlobError(f"trailing backslash in pattern segment: {seg!r}")
            parts.append(re.escape(seg[i + 1]))
            i += 2
        else:
            parts.append(re.escape(ch))
            i += 1
        if not parts[:-1]:
            dot_guard = wild
    return _Segment(regex=re.compile("".join(parts)), recursive=False, dot_guard=dot_guard)


@lru_cache(maxsize=1024)
def _compile_pattern(pattern: str) -> tuple[_Segment, ...]:
    """Validate and compile a pattern into per-segment matchers."""
    if pattern.startswith(_SEP):
        raise PathGlobError(f"pattern must be relative: {pattern!r}")
    segments = []
    for seg in pattern.split(_SEP):
        if seg == "":
            raise PathGlobError(f"pattern has an empty segment: {pattern!r}")
        if seg in (".", ".."):
            raise PathGlobError(f"pattern must not contain {seg!r} segments: {pattern!r}")
        segments.append(_compile_segment(seg))
    return tuple(segments)


def _segment_matches(seg: _Segment, name: str) -> bool:
    if seg.dot_guard and name.startswith("."):
        return False
    assert seg.regex is not None
    return seg.regex.fullmatch(name) is not None


def _closure(states: set[int], segments: tuple[_Segment, ...]) -> set[int]:
    """Add states reachable by a ``**`` consuming zero segments."""
    out = set(states)
    stack = list(states)
    while stack:
        idx = stack.pop()
        if idx < len(segments) and segments[idx].recursive and idx + 1 not in out:
            out.add(idx + 1)
            stack.append(idx + 1)
    return out


def match_path(pattern: str, path: str) -> bool:
    """Return whether the glob ``pattern`` matches the whole ``path``.

    A leading ``!`` is not interpreted here; use :func:`parse_rule` for
    negation.  Both arguments are validated.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be str, not {type(pattern).__name__}")
    _validate_pattern(pattern)
    validate_path(path)
    segments = _compile_pattern(pattern)
    names = path.split(_SEP)
    states = _closure({0}, segments)
    for name in names:
        nxt: set[int] = set()
        for idx in states:
            if idx >= len(segments):
                continue
            seg = segments[idx]
            if seg.recursive:
                # ``**`` may swallow this segment, unless it is dot-named.
                if not name.startswith("."):
                    nxt.add(idx)
            elif _segment_matches(seg, name):
                nxt.add(idx + 1)
        states = _closure(nxt, segments)
        if not states:
            return False
    return len(segments) in states


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`, honouring a leading ``!``."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION_PREFIX)
    pattern = text[1:] if negated else text
    if not pattern:
        raise PathGlobError("rule has no pattern after '!'" if negated else "rule must not be empty")
    return GlobRule(pattern=pattern, negated=negated)


_RuleLike = Union[GlobRule, str]


def _coerce_rules(rules: Sequence[_RuleLike]) -> tuple[GlobRule, ...]:
    if not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    out: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            out.append(item)
        elif isinstance(item, str):
            out.append(parse_rule(item))
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(item).__name__}")
    return tuple(out)


def _coerce_paths(paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError(f"paths must be an iterable of str, not {type(paths).__name__}")
    checked = [validate_path(p) for p in paths]
    return tuple(sorted(set(checked)))


def resolve_matches(rules: Sequence[_RuleLike], paths: Iterable[str]) -> tuple[GlobMatch, ...]:
    """Return the kept paths, sorted, each with the index of its deciding rule.

    Rules are applied in order; the last matching rule decides.  A positive
    rule keeps the path, a negated rule drops it.  Paths matched by no rule
    are dropped.  All rules and paths are validated even when they cannot
    change the result.
    """
    compiled = _coerce_rules(rules)
    unique = _coerce_paths(paths)
    matches: list[GlobMatch] = []
    for path in unique:
        decided = None
        for index, rule in enumerate(compiled):
            if match_path(rule.pattern, path):
                decided = index
        if decided is not None and not compiled[decided].negated:
            matches.append(GlobMatch(path=path, rule_index=decided))
    return tuple(matches)


def filter_paths(rules: Sequence[_RuleLike], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted kept paths; see :func:`resolve_matches`."""
    return tuple(m.path for m in resolve_matches(rules, paths))
