"""POSIX glob matching over repository-relative paths (variant d30a-212).

Pattern syntax, matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters and ``?`` any one character.
* ``[abc]``, ``[a-z]``, ``[!a-z]`` and ``[[:digit:]]`` are bracket expressions.
* A segment that is exactly ``**`` matches zero or more segments.
* A backslash makes the next of ``* ? [ ] ! -`` literal.
* A leading ``!`` negates the rule.  Rules apply in order and the last one
  that matches a path wins; a path no rule matches is not selected.

As in POSIX, a leading ``.`` in a name is only matched by a literal ``.`` in
the pattern, so neither wildcards, brackets nor ``**`` select hidden names.
Matching is case-sensitive and never touches the filesystem.

Paths and patterns must be relative, without empty, ``.`` or ``..`` segments
or control characters.  Paths must not contain backslashes.  Anything invalid
raises :class:`PathGlobError`.
"""

from __future__ import annotations

import string
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = ["GlobRule", "MatchResult", "PathGlobError", "match_paths", "path_matches"]

_RECURSIVE = "**"
_ESCAPABLE = frozenset("*?[]!-")
_CLASSES = {
    "alnum": string.ascii_letters + string.digits,
    "alpha": string.ascii_letters,
    "blank": " \t",
    "cntrl": "".join(map(chr, range(32))) + "\x7f",
    "digit": string.digits,
    "graph": string.ascii_letters + string.digits + string.punctuation,
    "lower": string.ascii_lowercase,
    "print": string.ascii_letters + string.digits + string.punctuation + " ",
    "punct": string.punctuation,
    "space": string.whitespace,
    "upper": string.ascii_uppercase,
    "xdigit": string.hexdigits,
}


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or argument types."""


@dataclass(frozen=True)
class _CharSet:
    """One character position: the inclusive ``ranges`` it accepts or rejects."""

    ranges: tuple[tuple[str, str], ...]
    negated: bool = False
    literal: bool = False  # written as itself, not inside brackets

    def accepts(self, char: str) -> bool:
        return any(low <= char <= high for low, high in self.ranges) != self.negated


# A segment is "**" or a tuple of tokens, where None stands for "*".
_Segment = str | tuple[_CharSet | None, ...]


@dataclass(frozen=True)
class GlobRule:
    """One validated pattern; ``negated`` is true when it starts with ``!``."""

    pattern: str
    negated: bool = field(init=False)
    _segments: tuple[_Segment, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise PathGlobError(f"pattern must be a string, got {type(self.pattern).__name__}")
        negated = self.pattern.startswith("!")
        body = self.pattern[1:] if negated else self.pattern
        segments = tuple(_compile_segment(part) for part in _split(body, "pattern"))
        object.__setattr__(self, "negated", negated)
        object.__setattr__(self, "_segments", segments)

    def matches(self, path: str) -> bool:
        """Return whether the pattern body matches ``path``, ignoring negation."""
        return _match_segments(self._segments, _split_path(path))


@dataclass(frozen=True)
class MatchResult:
    """Sorted, de-duplicated outcome of :func:`match_paths`.

    ``matched`` holds the selected paths.  ``excluded`` holds paths that an
    earlier rule selected but a negation finally removed.  Both are in Unicode
    code point order.
    """

    matched: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()


def match_paths(paths: Iterable[str], patterns: list[str] | tuple[str, ...]) -> MatchResult:
    """Apply the ordered ``patterns`` to every path in ``paths``.

    All patterns and paths are validated, even when the other input is empty.
    """
    rules = _compile_rules(patterns)
    if isinstance(paths, (str, bytes, Mapping)) or not isinstance(paths, Iterable):
        raise PathGlobError("paths must be an iterable of strings")
    checked = {path: _split_path(path) for path in _strings(paths, "path")}
    matched: list[str] = []
    excluded: list[str] = []
    for path in sorted(checked):
        selected, was_selected = _evaluate(rules, checked[path])
        if selected:
            matched.append(path)
        elif was_selected:
            excluded.append(path)
    return MatchResult(tuple(matched), tuple(excluded))


def path_matches(path: str, patterns: list[str] | tuple[str, ...]) -> bool:
    """Return whether the ordered ``patterns`` select ``path``."""
    return _evaluate(_compile_rules(patterns), _split_path(path))[0]


def _strings(values: Iterable[object], kind: str) -> Iterable[str]:
    for value in values:
        if not isinstance(value, str):
            raise PathGlobError(f"{kind} must be a string, got {type(value).__name__}")
        yield value


def _compile_rules(patterns: list[str] | tuple[str, ...]) -> tuple[GlobRule, ...]:
    # Rule order is significant, so unordered collections are refused.
    if not isinstance(patterns, (list, tuple)):
        raise PathGlobError("patterns must be a list or tuple of strings")
    return tuple(GlobRule(pattern) for pattern in patterns)


def _evaluate(rules: tuple[GlobRule, ...], names: tuple[str, ...]) -> tuple[bool, bool]:
    """Return (finally selected, selected by any rule along the way)."""
    selected = was_selected = False
    for rule in rules:
        if _match_segments(rule._segments, names):
            selected = not rule.negated
            was_selected = was_selected or selected
    return selected, was_selected


def _split(text: str, kind: str) -> tuple[str, ...]:
    if not text:
        raise PathGlobError(f"{kind} must be non-empty")
    if any(ord(char) < 32 or ord(char) == 127 for char in text):
        raise PathGlobError(f"{kind} contains a control character: {text!r}")
    if text.startswith("/"):
        raise PathGlobError(f"{kind} must be relative: {text!r}")
    parts = tuple(text.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise PathGlobError(f"{kind} has an empty, '.' or '..' segment: {text!r}")
    return parts


def _split_path(path: str) -> tuple[str, ...]:
    if not isinstance(path, str):
        raise PathGlobError(f"path must be a string, got {type(path).__name__}")
    if "\\" in path:
        raise PathGlobError(f"path must use '/' separators: {path!r}")
    return _split(path, "path")


def _compile_segment(part: str) -> _Segment:
    if part == _RECURSIVE:
        return _RECURSIVE
    tokens: list[_CharSet | None] = []
    index = 0
    while index < len(part):
        char = part[index]
        if char == "*":
            if tokens and tokens[-1] is None:
                raise PathGlobError(f"'**' must be a whole segment: {part!r}")
            tokens.append(None)
            index += 1
        elif char == "?":
            tokens.append(_CharSet((), negated=True))
            index += 1
        elif char == "[":
            charset, index = _parse_bracket(part, index)
            tokens.append(charset)
        else:
            literal, index = _read_char(part, index)
            tokens.append(_CharSet(((literal, literal),), literal=True))
    return tuple(tokens)


def _read_char(part: str, index: int) -> tuple[str, int]:
    """Read one possibly escaped character, returning it and the next index."""
    if part[index] != "\\":
        return part[index], index + 1
    escaped = part[index + 1 : index + 2]
    if escaped not in _ESCAPABLE:
        raise PathGlobError(f"invalid escape in segment: {part!r}")
    return escaped, index + 2


def _parse_bracket(part: str, start: int) -> tuple[_CharSet, int]:
    """Parse the bracket expression opening at ``part[start]``."""
    index = start + 1
    negated = part.startswith("!", index)
    index += negated
    if part.startswith("^", index):
        raise PathGlobError(f"use '!' to negate a bracket expression: {part!r}")
    first = index
    ranges: list[tuple[str, str]] = []
    while index < len(part):
        if part[index] == "]" and index > first:
            return _CharSet(tuple(ranges), negated), index + 1
        if part.startswith(("[.", "[="), index):
            raise PathGlobError(f"collating and equivalence classes are unsupported: {part!r}")
        if part.startswith("[:", index):
            end = part.find(":]", index + 2)
            name = part[index + 2 : end] if end >= 0 else ""
            if name not in _CLASSES:
                raise PathGlobError(f"invalid character class: {part!r}")
            ranges.extend((char, char) for char in _CLASSES[name])
            index = end + 2
            if part.startswith("-", index) and not part.startswith("-]", index):
                raise PathGlobError(f"a character class cannot start a range: {part!r}")
            continue
        # An unescaped "-" is literal only as the first or last member.
        if part[index] == "-" and index != first and not part.startswith("-]", index):
            raise PathGlobError(f"ambiguous '-' in bracket expression: {part!r}")
        low, index = _read_char(part, index)
        high = low
        if part.startswith("-", index) and index + 1 < len(part) and part[index + 1] != "]":
            if part.startswith(("[:", "[.", "[="), index + 1):
                raise PathGlobError(f"a character class cannot end a range: {part!r}")
            high, index = _read_char(part, index + 1)
            if high < low:
                raise PathGlobError(f"reversed range in bracket expression: {part!r}")
        ranges.append((low, high))
    raise PathGlobError(f"unterminated bracket expression: {part!r}")


def _match_name(tokens: tuple[_CharSet | None, ...], name: str) -> bool:
    """Match one segment, backtracking only to the latest ``*``."""
    if name.startswith(".") and tokens[0] != _CharSet(((".", "."),), literal=True):
        return False
    token_index = name_index = 0
    star = resume = -1
    while name_index < len(name):
        token = tokens[token_index] if token_index < len(tokens) else None
        if token_index < len(tokens) and token is None:
            star, resume = token_index, name_index
            token_index += 1
        elif token is not None and token.accepts(name[name_index]):
            token_index += 1
            name_index += 1
        elif star >= 0:
            resume += 1
            token_index, name_index = star + 1, resume
        else:
            return False
    return all(token is None for token in tokens[token_index:])


def _match_segments(segments: tuple[_Segment, ...], names: tuple[str, ...]) -> bool:
    # reachable[i] is true when the segments seen so far can consume names[:i].
    reachable = [True] + [False] * len(names)
    for segment in segments:
        following = [False] * len(reachable)
        if segment == _RECURSIVE:
            following[0] = reachable[0]
            for index, name in enumerate(names, 1):
                following[index] = reachable[index] or (
                    following[index - 1] and not name.startswith(".")
                )
        else:
            for index, name in enumerate(names, 1):
                following[index] = reachable[index - 1] and _match_name(segment, name)
        reachable = following
    return reachable[-1]
