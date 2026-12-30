"""POSIX glob matching over repository-relative paths (variant d30a-182).

Pattern syntax, matched one ``/``-separated segment at a time:

- ``*`` matches any run of characters and ``?`` matches one; neither crosses ``/``.
- ``[...]`` matches one character, ``[!...]`` negates, and ranges and the POSIX
  classes such as ``[[:digit:]]`` (ASCII) are supported.
- A backslash makes the next character literal.
- A segment that is exactly ``**`` matches zero or more whole segments.
- A leading ``.`` in a name is matched only by a literal ``.`` in the pattern,
  so ``*``, ``?``, ``[...]`` and ``**`` skip hidden files and directories.

A rule starting with ``!`` excludes what it matches.  Rules apply in order and
the last matching rule wins; a path that no rule matches is not selected.

Paths and patterns must be relative, without ``.``, ``..`` or empty segments.
Anything malformed raises :class:`PathGlobError`.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

__all__ = ["GlobRule", "PathGlobError", "match_path", "match_paths", "parse_rule"]

_RECURSIVE = "**"
_ANY_CHAR = re.compile(".", re.DOTALL)
_CLASSES = {
    name: re.escape(chars)
    for name, chars in {
        "alnum": string.ascii_letters + string.digits,
        "alpha": string.ascii_letters,
        "blank": " \t",
        "cntrl": "".join(map(chr, range(32))) + "\x7f",
        "digit": string.digits,
        "graph": "".join(map(chr, range(33, 127))),
        "lower": string.ascii_lowercase,
        "print": "".join(map(chr, range(32, 127))),
        "punct": string.punctuation,
        "space": string.whitespace,
        "upper": string.ascii_uppercase,
        "xdigit": string.hexdigits,
    }.items()
}


class PathGlobError(ValueError):
    """Raised for malformed or unsafe paths, patterns and rules."""


@dataclass(frozen=True)
class _Segment:
    # ``None`` in ``tokens`` stands for ``*``.
    tokens: tuple[re.Pattern[str] | None, ...]
    explicit_dot: bool

    def matches(self, name: str) -> bool:
        if name.startswith(".") and not self.explicit_dot:
            return False
        return _run(
            self.tokens,
            name,
            absorbs=lambda _: True,
            matches=lambda token, char: token.fullmatch(char) is not None,
        )


@dataclass(frozen=True)
class GlobRule:
    """One validated include (or, with ``negated``, exclude) glob.

    ``pattern`` carries no ``!`` marker; a literal leading ``!`` is written
    ``\\!``.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile(self.pattern)


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`, reading a leading ``!`` as negation."""
    if not isinstance(text, str):
        raise PathGlobError(f"rule must be a string, got {type(text).__name__}")
    negated = text.startswith("!")
    return GlobRule(text[1:] if negated else text, negated)


def match_path(path: str, pattern: str) -> bool:
    """Return whether ``path`` matches the single glob ``pattern`` (no negation)."""
    segments = _compile(pattern)
    return _match_segments(segments, _split(path, "path"))


def match_paths(
    paths: Iterable[str], rules: Sequence[str | GlobRule]
) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Sorting is by Unicode code point, so the result does not depend on the order
    of ``paths``.  ``rules`` must be an ordered sequence because the last
    matching rule wins.  All input is validated before any matching.
    """
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PathGlobError("rules must be a sequence of rules")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of strings")

    compiled = []
    for item in rules:
        rule = item if isinstance(item, GlobRule) else parse_rule(item)
        compiled.append((_compile(rule.pattern), rule.negated))
    split = {path: _split(path, "path") for path in paths}

    selected = []
    for path, names in split.items():
        included = False
        for segments, negated in compiled:
            if _match_segments(segments, names):
                included = not negated
        if included:
            selected.append(path)
    return tuple(sorted(selected))


def _split(text: str, label: str) -> list[str]:
    if not isinstance(text, str):
        raise PathGlobError(f"{label} must be a string, got {type(text).__name__}")
    if not text:
        raise PathGlobError(f"{label} must be a non-empty string")
    if "\0" in text:
        raise PathGlobError(f"{label} must not contain NUL: {text!r}")
    parts = text.split("/")
    if "" in parts:
        raise PathGlobError(
            f"{label} must be relative without empty segments: {text!r}"
        )
    if "." in parts or ".." in parts:
        raise PathGlobError(f"{label} must not contain '.' or '..': {text!r}")
    return parts


def _compile(pattern: str) -> tuple[_Segment | None, ...]:
    """Validate ``pattern``; ``None`` in the result stands for ``**``."""
    parts = _split(pattern, "pattern")
    if pattern.startswith("!"):
        raise PathGlobError(f"unescaped leading '!' in pattern: {pattern!r}")
    return tuple(
        None if part == _RECURSIVE else _compile_segment(part, pattern)
        for part in parts
    )


def _compile_segment(segment: str, pattern: str) -> _Segment:
    tokens: list[re.Pattern[str] | None] = []
    literals: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        index += 1
        if char == "*":
            if segment[index : index + 1] == "*":
                raise PathGlobError(f"'**' must be a whole segment: {pattern!r}")
            tokens.append(None)
        elif char == "?":
            tokens.append(_ANY_CHAR)
        elif char == "[":
            token, index = _compile_bracket(segment, index, pattern)
            tokens.append(token)
        else:
            if char == "\\":
                char, index = _escaped(segment, index, pattern)
            tokens.append(re.compile(re.escape(char)))
            literals.append(char)
    # An escaped spelling such as "\.\." is still traversal.
    if len(literals) == len(tokens) and "".join(literals) in (".", ".."):
        raise PathGlobError(f"pattern must not contain '.' or '..': {pattern!r}")
    return _Segment(tuple(tokens), segment.startswith((".", "\\.")))


def _escaped(segment: str, index: int, pattern: str) -> tuple[str, int]:
    if index >= len(segment):
        raise PathGlobError(f"dangling backslash in pattern: {pattern!r}")
    return segment[index], index + 1


def _compile_bracket(
    segment: str, index: int, pattern: str
) -> tuple[re.Pattern[str], int]:
    """Compile the bracket expression whose ``[`` ends just before ``index``."""

    def fail(reason: str) -> PathGlobError:
        return PathGlobError(f"{reason} in pattern: {pattern!r}")

    def read_char(position: int) -> tuple[str, int]:
        if segment.startswith(("[:", "[.", "[="), position):
            raise fail("unsupported bracket construct")
        if segment[position] == "\\":
            return _escaped(segment, position + 1, pattern)
        return segment[position], position + 1

    negated = segment.startswith("!", index)
    index += negated
    if segment.startswith("^", index):
        raise fail("leading '^' in bracket expression")
    start = index
    parts: list[str] = []
    # A range cannot start at a class or at the end of another range.
    can_range = True
    while index < len(segment):
        if segment[index] == "]" and index > start:
            prefix = "^" if negated else ""
            return re.compile(f"[{prefix}{''.join(parts)}]"), index + 1
        if segment.startswith("[:", index):
            end = segment.find(":]", index + 2)
            name = segment[index + 2 : end] if end >= 0 else ""
            if name not in _CLASSES:
                raise fail("unknown character class")
            parts.append(_CLASSES[name])
            index = end + 2
            can_range = False
        else:
            if (
                not can_range
                and segment[index] == "-"
                and segment[index + 1 : index + 2] != "]"
            ):
                raise fail("ambiguous '-' in bracket expression")
            low, index = read_char(index)
            can_range = True
            if segment[index : index + 1] == "-" and segment[index + 1 : index + 2] not in (
                "",
                "]",
            ):
                high, index = read_char(index + 1)
                if high < low:
                    raise fail("reversed range")
                parts.append(f"{re.escape(low)}-{re.escape(high)}")
                can_range = False
            else:
                parts.append(re.escape(low))
    raise fail("unterminated bracket expression")


def _match_segments(
    segments: tuple[_Segment | None, ...], names: list[str]
) -> bool:
    return _run(
        segments,
        names,
        absorbs=lambda name: not name.startswith("."),
        matches=_Segment.matches,
    )


def _run(
    tokens: tuple,
    items: Sequence[str],
    *,
    absorbs: Callable[[str], bool],
    matches: Callable,
) -> bool:
    """Match ``items`` against ``tokens``, where ``None`` absorbs zero or more.

    Tracks every reachable token position, so there is no exponential
    backtracking.
    """

    def close(states: set[int]) -> set[int]:
        for position in range(len(tokens)):
            if position in states and tokens[position] is None:
                states.add(position + 1)
        return states

    states = close({0})
    for item in items:
        reached = set()
        for position in states:
            if position == len(tokens):
                continue
            token = tokens[position]
            if token is None:
                if absorbs(item):
                    reached.add(position)
            elif matches(token, item):
                reached.add(position + 1)
        states = close(reached)
    return len(tokens) in states
