"""POSIX-style glob matching for relative repository paths (variant d28f-142).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` matches exactly
  one, and ``[...]`` matches one character from a set (``[!...]`` or
  ``[^...]`` negates it; ranges such as ``a-z`` are allowed).  None of them
  ever match ``/``.  An unterminated ``[`` is a literal character.
* A segment that is exactly ``**`` matches zero or more whole segments; as the
  final segment it matches one or more, so ``src/**`` matches everything
  below ``src`` but not ``src`` itself.
* A backslash escapes the next character, e.g. ``\\*`` matches a literal ``*``.
* Following POSIX, a leading ``.`` in a segment is only matched by a literal
  ``.``, unless ``match_dotfiles=True``.

A :class:`GlobMatcher` holds an ordered list of :class:`GlobRule` objects.  A
rule written with a leading ``!`` is a negation; for each path the last
matching rule decides whether it is selected, and paths matched by no rule are
not selected.

Both patterns and paths must be relative POSIX paths: absolute paths, empty
segments, NUL bytes and ``.``/``..`` segments are rejected with
:class:`PathGlobError`, so a pattern or path can never traverse outside the
root.  Paths additionally may not contain backslashes.  Selected paths are
returned de-duplicated and sorted segment by segment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or arguments."""


def validate_path(path: object) -> str:
    """Return ``path`` if it is a safe relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise PathGlobError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise PathGlobError("path must be a non-empty string")
    if "\x00" in path:
        raise PathGlobError(f"path contains a NUL byte: {path!r}")
    if "\\" in path:
        raise PathGlobError(f"path must use '/' separators only: {path!r}")
    if path.startswith("/"):
        raise PathGlobError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if not segment:
            raise PathGlobError(f"path contains an empty segment: {path!r}")
        if segment in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"path contains a traversal segment: {path!r}")
    return path


def _validate_pattern(pattern: object) -> str:
    if not isinstance(pattern, str):
        raise PathGlobError(f"pattern must be a string, got {type(pattern).__name__}")
    if not pattern:
        raise PathGlobError("pattern must be a non-empty string")
    if "\x00" in pattern:
        raise PathGlobError(f"pattern contains a NUL byte: {pattern!r}")
    if pattern.startswith("/"):
        raise PathGlobError(f"pattern must be relative: {pattern!r}")
    for segment in pattern.split("/"):
        if not segment:
            raise PathGlobError(f"pattern contains an empty segment: {pattern!r}")
        if re.sub(r"\\(.)", r"\1", segment) in _TRAVERSAL_SEGMENTS:
            raise PathGlobError(f"pattern contains a traversal segment: {pattern!r}")
    return pattern


def _translate_bracket(pattern: str, start: int) -> tuple[str, int] | None:
    """Translate the bracket expression opening at ``start``.

    Returns the regex class and the index just past ``]``, or ``None`` when the
    bracket is unterminated and ``[`` should be treated literally.
    """
    i = start + 1
    negated = i < len(pattern) and pattern[i] in "!^"
    if negated:
        i += 1
    members: list[str] = []
    first = True
    while i < len(pattern):
        char = pattern[i]
        if char == "]" and not first:
            break
        first = False
        if char == "\\":
            if i + 1 >= len(pattern):
                return None
            i += 1
            char = pattern[i]
        if i + 2 < len(pattern) and pattern[i + 1] == "-" and pattern[i + 2] != "]":
            high = pattern[i + 2]
            if high < char:
                raise PathGlobError(f"invalid range {char}-{high} in pattern: {pattern!r}")
            members.append(f"{re.escape(char)}-{re.escape(high)}")
            i += 3
            continue
        members.append(re.escape(char))
        i += 1
    else:
        return None
    body = "".join(members)
    return (f"[^/{body}]" if negated else f"[{body}]"), i + 1


def _translate_segment(segment: str, match_dotfiles: bool) -> str:
    parts: list[str] = []
    if not match_dotfiles and not segment.startswith((".", "\\.")):
        parts.append(r"(?!\.)")
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            while i + 1 < len(segment) and segment[i + 1] == "*":
                i += 1
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            bracket = _translate_bracket(segment, i)
            if bracket is not None:
                parts.append(bracket[0])
                i = bracket[1]
                continue
            parts.append(re.escape(char))
        elif char == "\\":
            if i + 1 >= len(segment):
                raise PathGlobError(f"pattern ends with a dangling escape: {segment!r}")
            i += 1
            parts.append(re.escape(segment[i]))
        else:
            parts.append(re.escape(char))
        i += 1
    return "".join(parts)


@lru_cache(maxsize=256)
def _compile(pattern: str, match_dotfiles: bool) -> re.Pattern[str]:
    any_segment = "[^/]+" if match_dotfiles else r"(?!\.)[^/]+"
    # Adjacent ``**`` segments are equivalent to a single one.
    collapsed: list[str] = []
    for segment in pattern.split("/"):
        if not (segment == _RECURSIVE and collapsed[-1:] == [_RECURSIVE]):
            collapsed.append(segment)
    parts: list[str] = []
    for i, segment in enumerate(collapsed):
        last = i == len(collapsed) - 1
        if segment == _RECURSIVE:
            parts.append(f"{any_segment}(?:/{any_segment})*" if last else f"(?:{any_segment}/)*")
        else:
            parts.append(_translate_segment(segment, match_dotfiles) + ("" if last else "/"))
    return re.compile("".join(parts))


def glob_match(pattern: str, path: str, *, match_dotfiles: bool = False) -> bool:
    """Return whether ``path`` matches the glob ``pattern`` (no negation)."""
    regex = _compile(_validate_pattern(pattern), match_dotfiles)
    return regex.fullmatch(validate_path(path)) is not None


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Return validated ``paths`` de-duplicated and sorted segment by segment."""
    if isinstance(paths, str):
        raise PathGlobError("paths must be an iterable of strings, not a string")
    unique = {validate_path(path) for path in paths}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


@dataclass(frozen=True)
class GlobRule:
    """A single glob pattern, optionally negated."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        _validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        _compile(self.pattern, False)  # surface malformed patterns eagerly

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse ``text``; a leading ``!`` marks a negation (``\\!`` is literal)."""
        if isinstance(text, str) and text.startswith(_NEGATION):
            return cls(text[len(_NEGATION) :], negated=True)
        return cls(text)

    def matches(self, path: str, *, match_dotfiles: bool = False) -> bool:
        """Return whether ``path`` matches the pattern, ignoring negation."""
        return glob_match(self.pattern, path, match_dotfiles=match_dotfiles)


@dataclass(frozen=True)
class GlobMatcher:
    """An ordered rule list where the last matching rule wins."""

    rules: tuple[GlobRule, ...] = ()
    match_dotfiles: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.rules, tuple) or not all(isinstance(rule, GlobRule) for rule in self.rules):
            raise PathGlobError("rules must be a tuple of GlobRule")
        if not isinstance(self.match_dotfiles, bool):
            raise PathGlobError("match_dotfiles must be a bool")

    @classmethod
    def from_patterns(cls, patterns: Iterable[str], *, match_dotfiles: bool = False) -> GlobMatcher:
        """Build a matcher from pattern strings, ``!`` prefixes negating."""
        if isinstance(patterns, str):
            raise PathGlobError("patterns must be an iterable of strings, not a string")
        return cls(tuple(GlobRule.parse(text) for text in patterns), match_dotfiles=match_dotfiles)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` is selected by the rules."""
        validate_path(path)
        for rule in reversed(self.rules):
            if rule.matches(path, match_dotfiles=self.match_dotfiles):
                return not rule.negated
        return False

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the selected ``paths``, de-duplicated and sorted."""
        return tuple(path for path in sort_paths(paths) if self.matches(path))


def filter_paths(
    patterns: Iterable[str], paths: Iterable[str], *, match_dotfiles: bool = False
) -> tuple[str, ...]:
    """Return ``paths`` selected by ``patterns``, de-duplicated and sorted."""
    return GlobMatcher.from_patterns(patterns, match_dotfiles=match_dotfiles).filter(paths)
