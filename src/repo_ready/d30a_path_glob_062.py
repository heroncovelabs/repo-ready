"""POSIX-style path globbing with ``**``, negation and deterministic output.

:func:`path_glob` takes an ordered list of glob rules and a collection of
repository-relative paths and returns the sorted paths that the rules select.

Pattern syntax (matched one ``/``-separated segment at a time):

* ``*`` matches any run of characters within one segment;
* ``?`` matches exactly one character within one segment;
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]`` negates
  it, and ``a-z`` denotes a range; a ``]`` right after ``[`` or ``[!`` is literal;
* ``\\`` escapes the following character;
* a segment that is exactly ``**`` matches zero or more whole segments;
* as in POSIX pathname expansion, ``*``, ``?``, ``[...]`` and ``**`` never match
  a segment that starts with ``.`` (a leading dot must be written literally).

Rules are applied in order and the last rule that matches a path decides it:
a plain rule selects the path and a rule starting with ``!`` deselects it.
A leading ``\\!`` is a literal ``!``.  A path that no rule selects is omitted.

Absolute paths, empty segments, ``.`` and ``..`` segments, NUL characters and
malformed bracket or escape syntax are rejected with :class:`GlobSyntaxError`
rather than silently matched.  Wrong Python types raise :class:`TypeError`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "GlobRule",
    "GlobResult",
    "GlobSyntaxError",
    "parse_rule",
    "path_glob",
    "match_pattern",
]

_SEP = "/"
_RECURSIVE = "**"
_NEGATE = "!"
_ESCAPE = "\\"
_DOT = "."
_DOTDOT = ".."


class GlobSyntaxError(ValueError):
    """Raised for malformed glob patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One parsed rule: ``pattern`` is the body without any leading ``!``."""

    pattern: str
    negated: bool = False


@dataclass(frozen=True)
class GlobResult:
    """Sorted, de-duplicated paths selected by the rules."""

    matches: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.matches)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise GlobSyntaxError(f"{what} must not be empty")
    if "\x00" in value:
        raise GlobSyntaxError(f"{what} must not contain NUL characters")
    return value


def _check_relative(value: str, what: str) -> None:
    if value.startswith(_SEP):
        raise GlobSyntaxError(f"{what} must be relative, got {value!r}")
    for segment in value.split(_SEP):
        if segment == "":
            raise GlobSyntaxError(f"{what} has an empty segment: {value!r}")
        if segment in (_DOT, _DOTDOT):
            raise GlobSyntaxError(f"{what} must not contain {segment!r} segments: {value!r}")


def _check_sequence(value: object, what: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{what} must be a list or tuple, not {type(value).__name__}")
    return value


def parse_rule(text: object) -> GlobRule:
    """Parse one rule string such as ``"src/**/*.py"`` or ``"!src/gen/*"``."""
    body = _check_text(text, "rule")
    negated = body.startswith(_NEGATE)
    if negated:
        body = body[1:]
    if not body:
        raise GlobSyntaxError(f"rule {text!r} has no pattern after '!'")
    _validate_pattern(body)
    return GlobRule(pattern=body, negated=negated)


def _validate_pattern(pattern: str) -> None:
    _check_relative(pattern, "pattern")
    for segment in pattern.split(_SEP):
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise GlobSyntaxError(f"'**' must be a whole segment: {pattern!r}")
        _compile_segment(segment)


# ---------------------------------------------------------------------------
# Segment compilation: tokens are ("lit", ch), ("any",), ("star",), ("set", neg, chars, ranges)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _compile_segment(segment: str) -> tuple[tuple, ...]:
    tokens: list[tuple] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == _ESCAPE:
            if i + 1 >= n:
                raise GlobSyntaxError(f"trailing escape character in {segment!r}")
            tokens.append(("lit", segment[i + 1]))
            i += 2
        elif ch == "*":
            if not tokens or tokens[-1] != ("star",):
                tokens.append(("star",))
            i += 1
        elif ch == "?":
            tokens.append(("any",))
            i += 1
        elif ch == "[":
            token, i = _compile_set(segment, i)
            tokens.append(token)
        else:
            tokens.append(("lit", ch))
            i += 1
    return tuple(tokens)


def _compile_set(segment: str, start: int) -> tuple[tuple, int]:
    i = start + 1
    n = len(segment)
    negated = False
    if i < n and segment[i] in "!^":
        negated = True
        i += 1
    singles: list[str] = []
    ranges: list[tuple[str, str]] = []
    first = True
    while True:
        if i >= n:
            raise GlobSyntaxError(f"unterminated '[' in {segment!r}")
        ch = segment[i]
        if ch == "]" and not first:
            i += 1
            break
        first = False
        if ch == _ESCAPE:
            if i + 1 >= n:
                raise GlobSyntaxError(f"trailing escape character in {segment!r}")
            ch = segment[i + 1]
            i += 2
        else:
            i += 1
        if i + 1 < n and segment[i] == "-" and segment[i + 1] != "]":
            hi = segment[i + 1]
            i += 2
            if hi < ch:
                raise GlobSyntaxError(f"reversed range {ch}-{hi} in {segment!r}")
            ranges.append((ch, hi))
        else:
            singles.append(ch)
    return ("set", negated, "".join(singles), tuple(ranges)), i


def _set_contains(token: tuple, ch: str) -> bool:
    _, negated, singles, ranges = token
    hit = ch in singles or any(lo <= ch <= hi for lo, hi in ranges)
    return hit != negated


def _segment_matches(tokens: tuple[tuple, ...], name: str) -> bool:
    """Match one compiled segment against one path segment (dynamic programming)."""
    # reach[j] is True when tokens[:i] can match name[:j]
    reach = [False] * (len(name) + 1)
    reach[0] = True
    for token in tokens:
        nxt = [False] * (len(name) + 1)
        kind = token[0]
        if kind == "star":
            seen = False
            for j in range(len(name) + 1):
                seen = seen or reach[j]
                nxt[j] = seen
        else:
            for j in range(len(name)):
                if not reach[j]:
                    continue
                ch = name[j]
                if kind == "lit":
                    ok = ch == token[1]
                elif kind == "any":
                    ok = True
                else:
                    ok = _set_contains(token, ch)
                if ok:
                    nxt[j + 1] = True
        reach = nxt
        if not any(reach):
            return False
    return reach[len(name)]


def _leading_dot_ok(pattern_seg: str, name: str) -> bool:
    """POSIX rule: a segment starting with '.' needs an explicit literal '.'."""
    if not name.startswith(_DOT):
        return True
    return pattern_seg.startswith(_DOT)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def match_pattern(pattern: object, path: object) -> bool:
    """Return True when ``path`` matches ``pattern`` (no negation handling)."""
    pat = _check_text(pattern, "pattern")
    _validate_pattern(pat)
    target = _check_text(path, "path")
    _check_relative(target, "path")
    return _match_segments(tuple(pat.split(_SEP)), tuple(target.split(_SEP)))


def _match_segments(pats: tuple[str, ...], names: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def walk(pi: int, ni: int) -> bool:
        if pi == len(pats):
            return ni == len(names)
        seg = pats[pi]
        if seg == _RECURSIVE:
            if walk(pi + 1, ni):
                return True
            return (
                ni < len(names)
                and not names[ni].startswith(_DOT)
                and walk(pi, ni + 1)
            )
        if ni >= len(names):
            return False
        name = names[ni]
        if not _leading_dot_ok(seg, name):
            return False
        return _segment_matches(_compile_segment(seg), name) and walk(pi + 1, ni + 1)

    return walk(0, 0)


def path_glob(rules: object, paths: object) -> GlobResult:
    """Apply ordered ``rules`` to ``paths`` and return the selected paths sorted.

    ``rules`` is a list or tuple of rule strings (see :func:`parse_rule`);
    ``paths`` is a list or tuple of relative POSIX paths.  All input is
    validated before any matching happens.  Duplicate paths are reported once.
    """
    parsed = tuple(parse_rule(r) for r in _check_sequence(rules, "rules"))
    candidates: set[str] = set()
    for item in _check_sequence(paths, "paths"):
        candidates.add(_check_path(item))

    selected: list[str] = []
    for path in sorted(candidates):
        segments = tuple(path.split(_SEP))
        state = False
        for rule in parsed:
            if _match_segments(tuple(rule.pattern.split(_SEP)), segments):
                state = not rule.negated
        if state:
            selected.append(path)
    return GlobResult(matches=tuple(selected))


def _check_path(item: object) -> str:
    path = _check_text(item, "path")
    _check_relative(path, "path")
    return path
