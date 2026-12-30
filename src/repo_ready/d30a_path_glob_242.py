"""POSIX glob matching for relative repository paths (variant d30a-242).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` matches one;
* ``[...]`` matches one character from a set, with ``a-z`` ranges and a
  leading ``!`` (or ``^``) for negation; ``]`` is literal when it comes first;
* ``\\`` makes the next character literal;
* a segment that is exactly ``**`` matches zero or more whole segments, except
  as the last segment, where it matches one or more (``src/**`` covers the
  files under ``src`` but not ``src`` itself).

As in POSIX ``glob``, wildcards never match a leading ``.`` in a segment unless
``dotfiles=True``; a pattern segment that starts with a literal ``.`` always
can.

A :class:`GlobRule` prefixed with ``!`` is a negation.  :func:`select_paths`
applies rules in order and the last matching rule wins, so ``["**/*.py",
"!tests/**"]`` selects Python files outside ``tests``.  Results are
de-duplicated and sorted segment by segment, so they do not depend on input
order.

Paths and patterns must be relative POSIX paths without empty, ``.`` or ``..``
segments; anything else (including control characters) raises
:class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled glob pattern, optionally negated.

    Build rules with :func:`parse_rule`; ``pattern`` excludes the ``!`` prefix.
    """

    pattern: str
    negated: bool = False
    dotfiles: bool = False
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool) or not isinstance(self.dotfiles, bool):
            raise GlobError("negated and dotfiles must be booleans")
        object.__setattr__(self, "_regex", compile_pattern(self.pattern, dotfiles=self.dotfiles))

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches the pattern (ignoring negation)."""
        return self._regex.fullmatch(validate_path(path)) is not None


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe relative POSIX path."""
    _check_segments(path, "path")
    return path


def compile_pattern(pattern: str, *, dotfiles: bool = False) -> re.Pattern[str]:
    """Translate a glob ``pattern`` into a regular expression for ``fullmatch``."""
    segments = _check_segments(pattern, "pattern")
    any_segment = r"[^/]+" if dotfiles else r"(?!\.)[^/]+"
    parts: list[str] = []
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            if index > 0 and segments[index - 1] == _RECURSIVE:
                raise GlobError(f"pattern {pattern!r} repeats '**'")
            if index == last:
                parts.append(f"{any_segment}(?:/{any_segment})*")
            else:
                parts.append(f"(?:{any_segment}/)*")
            continue
        parts.append(_translate_segment(segment, pattern, dotfiles))
        if index != last:
            parts.append("/")
    return re.compile("".join(parts))


def match_path(pattern: str, path: str, *, dotfiles: bool = False) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return compile_pattern(pattern, dotfiles=dotfiles).fullmatch(validate_path(path)) is not None


def parse_rule(text: str, *, dotfiles: bool = False) -> GlobRule:
    """Parse a rule; a leading ``!`` negates it (write ``\\!`` for a literal ``!``)."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    pattern = text[1:] if negated else text
    if not pattern:
        raise GlobError(f"rule {text!r} has an empty pattern")
    return GlobRule(pattern, negated=negated, dotfiles=dotfiles)


def parse_rules(texts: Iterable[str], *, dotfiles: bool = False) -> tuple[GlobRule, ...]:
    """Parse an ordered collection of rules."""
    if isinstance(texts, (str, bytes)):
        raise GlobError("rules must be a collection of strings, not a single string")
    return tuple(parse_rule(text, dotfiles=dotfiles) for text in texts)


def sort_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Validate, de-duplicate and sort ``paths`` segment by segment."""
    if isinstance(paths, (str, bytes)):
        raise GlobError("paths must be a collection of strings, not a single string")
    unique = {validate_path(path) for path in paths}
    return tuple(sorted(unique, key=lambda path: path.split("/")))


def select_paths(
    paths: Iterable[str], rules: Iterable[str], *, dotfiles: bool = False
) -> tuple[str, ...]:
    """Return the sorted paths selected by ``rules``; the last matching rule wins."""
    parsed = parse_rules(rules, dotfiles=dotfiles)
    selected: list[str] = []
    for path in sort_paths(paths):
        included = False
        for rule in parsed:
            if rule.matches(path):
                included = not rule.negated
        if included:
            selected.append(path)
    return tuple(selected)


def _check_segments(value: str, label: str) -> list[str]:
    if not isinstance(value, str):
        raise GlobError(f"{label} must be a string, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{label} {value!r} contains control characters")
    if value.startswith("/"):
        raise GlobError(f"{label} {value!r} must be relative")
    segments = value.split("/")
    if "" in segments:
        raise GlobError(f"{label} {value!r} has an empty segment")
    if any(segment in _TRAVERSAL_SEGMENTS for segment in segments):
        raise GlobError(f"{label} {value!r} contains '.' or '..' segments")
    return segments


def _translate_segment(segment: str, pattern: str, dotfiles: bool) -> str:
    out: list[str] = []
    if not dotfiles and not segment.startswith((".", "\\.")):
        out.append(r"(?!\.)")
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise GlobError(f"pattern {pattern!r} ends a segment with '\\'")
            out.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            if segment.startswith("**", index):
                raise GlobError(f"pattern {pattern!r} uses '**' inside a segment")
            out.append(r"[^/]*")
            index += 1
        elif char == "?":
            out.append(r"[^/]")
            index += 1
        elif char == "[":
            bracket, index = _translate_bracket(segment, index, pattern)
            out.append(bracket)
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the ``[...]`` expression at ``segment[start]``; return it and the next index."""
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    chars: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"pattern {pattern!r} has an unclosed '['")
        char = segment[index]
        if char == "]" and not first:
            index += 1
            break
        first = False
        low, index = _bracket_char(segment, index, pattern)
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            high, index = _bracket_char(segment, index + 1, pattern)
            if low > high:
                raise GlobError(f"pattern {pattern!r} has a reversed range {low}-{high}")
            chars.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            chars.append(re.escape(low))
    body = "".join(chars)
    return (f"[^/{body}]" if negated else f"[{body}]"), index


def _bracket_char(segment: str, index: int, pattern: str) -> tuple[str, int]:
    if segment[index] == "\\":
        if index + 1 == len(segment):
            raise GlobError(f"pattern {pattern!r} ends a segment with '\\'")
        return segment[index + 1], index + 2
    return segment[index], index + 1
