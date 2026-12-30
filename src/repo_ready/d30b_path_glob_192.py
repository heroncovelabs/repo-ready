"""POSIX glob matching for relative repository paths (variant d30b-192).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment, ``?`` exactly one.
* ``[...]`` matches one character from a set; ``[!...]`` or ``[^...]``
  negates it.  Ranges (``a-z``) and POSIX classes (``[:digit:]``) are
  supported, and ``]`` is literal when it comes first in the set.
* A segment that is exactly ``**`` matches zero or more whole segments; as
  the final segment it matches one or more, so ``src/**`` covers everything
  below ``src`` but not ``src`` itself.
* ``\\`` escapes the next character.
* Following POSIX, a wildcard never matches a leading ``.`` in a segment:
  hidden names only match a pattern segment that starts with a literal dot.

:func:`select_paths` applies an ordered list of rules where a leading ``!``
negates a rule; the last rule matching a path decides whether it is kept.
Results are de-duplicated and sorted segment by segment, so the output is
deterministic regardless of input order.

Absolute paths, empty segments, ``.``/``..`` segments (traversal), control
characters and over-long values are rejected with :class:`GlobError`.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass, field

MAX_LENGTH = 4096
NEGATION = "!"
_RECURSIVE = "**"
_TRAVERSAL = frozenset({".", ".."})
_ANY_SEGMENT = r"(?!\.)[^/]+"
_NO_LEADING_DOT = r"(?!\.)"
_POSIX_CLASSES = {
    "alnum": "a-zA-Z0-9",
    "alpha": "a-zA-Z",
    "digit": "0-9",
    "lower": "a-z",
    "upper": "A-Z",
    "xdigit": "0-9A-Fa-f",
    "space": r" \t\n\r\f\v",
    "punct": re.escape(string.punctuation.replace("/", "")),
}


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A compiled selection rule.

    ``source`` is the rule as written, ``pattern`` the glob without its
    negation prefix.  Build instances with :func:`parse_rule`.
    """

    source: str
    pattern: str
    negated: bool
    regex: re.Pattern[str] = field(repr=False, compare=False)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return self.regex.fullmatch(validate_path(path)) is not None


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if len(value) > MAX_LENGTH:
        raise GlobError(f"{what} exceeds {MAX_LENGTH} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise GlobError(f"{what} contains a control character: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative: {value!r}")
    return value


def _split_segments(value: str, what: str) -> list[str]:
    segments = value.split("/")
    for segment in segments:
        if not segment:
            raise GlobError(f"{what} has an empty segment: {value!r}")
        if segment in _TRAVERSAL:
            raise GlobError(f"{what} contains a traversal segment {segment!r}: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` unchanged if it is a clean relative POSIX path."""
    text = _check_text(path, "path")
    _split_segments(text, "path")
    return text


def _parse_bracket(segment: str, start: int) -> tuple[str, int]:
    """Translate the bracket expression at ``segment[start]``; return (regex, end)."""
    i = start + 1
    negate = i < len(segment) and segment[i] in "!^"
    if negate:
        i += 1
    items: list[str] = []
    first = True
    while True:
        if i >= len(segment):
            raise GlobError(f"unclosed '[' in segment {segment!r}")
        ch = segment[i]
        if ch == "]" and not first:
            break
        first = False
        if segment.startswith("[:", i):
            end = segment.find(":]", i + 2)
            if end == -1:
                raise GlobError(f"unclosed character class in segment {segment!r}")
            name = segment[i + 2 : end]
            if name not in _POSIX_CLASSES:
                raise GlobError(f"unknown character class [:{name}:] in segment {segment!r}")
            items.append(_POSIX_CLASSES[name])
            i = end + 2
            continue
        if ch == "\\":
            i += 1
            if i >= len(segment):
                raise GlobError(f"dangling escape in segment {segment!r}")
            ch = segment[i]
        i += 1
        if i + 1 < len(segment) and segment[i] == "-" and segment[i + 1] != "]":
            high = segment[i + 1]
            if high == "\\":
                if i + 2 >= len(segment):
                    raise GlobError(f"dangling escape in segment {segment!r}")
                high = segment[i + 2]
                i += 1
            if high < ch:
                raise GlobError(f"reversed range {ch}-{high} in segment {segment!r}")
            items.append(f"{re.escape(ch)}-{re.escape(high)}")
            i += 2
        else:
            items.append(re.escape(ch))
    body = "".join(items)
    # A range such as ``+-0`` spans ``/``; a set must never match a separator.
    regex = f"[^/{body}]" if negate else f"(?!/)[{body}]"
    return regex, i + 1


def _translate_segment(segment: str) -> str:
    parts: list[str] = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        if ch == "*":
            if segment.startswith(_RECURSIVE, i):
                raise GlobError(f"'**' must be a whole path segment: {segment!r}")
            parts.append("[^/]*")
            i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            regex, i = _parse_bracket(segment, i)
            parts.append(regex)
        elif ch == "\\":
            if i + 1 >= len(segment):
                raise GlobError(f"dangling escape in segment {segment!r}")
            parts.append(re.escape(segment[i + 1]))
            i += 2
        else:
            parts.append(re.escape(ch))
            i += 1
    prefix = _NO_LEADING_DOT if segment[0] in "*?[" else ""
    return prefix + "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a glob ``pattern`` (no negation prefix) to a full-match regex."""
    text = _check_text(pattern, "pattern")
    segments = _split_segments(text, "pattern")
    collapsed = [
        seg for i, seg in enumerate(segments) if not (seg == _RECURSIVE and i > 0 and segments[i - 1] == _RECURSIVE)
    ]
    out: list[str] = []
    need_separator = False
    for i, segment in enumerate(collapsed):
        last = i == len(collapsed) - 1
        if segment != _RECURSIVE:
            if need_separator:
                out.append("/")
            out.append(_translate_segment(segment))
            need_separator = True
        elif last and need_separator:
            out.append(f"(?:/{_ANY_SEGMENT})+")
        elif last:
            out.append(f"{_ANY_SEGMENT}(?:/{_ANY_SEGMENT})*")
        else:
            if need_separator:
                out.append("/")
            out.append(f"(?:{_ANY_SEGMENT}/)*")
            need_separator = False
    return re.compile("".join(out))


def parse_rule(rule: str) -> GlobRule:
    """Parse a rule; a leading ``!`` negates it (use ``\\!`` for a literal ``!``)."""
    text = _check_text(rule, "rule")
    negated = text.startswith(NEGATION)
    pattern = text[len(NEGATION) :] if negated else text
    if negated and not pattern:
        raise GlobError("negation rule '!' has no pattern")
    return GlobRule(source=text, pattern=pattern, negated=negated, regex=compile_pattern(pattern))


def glob_match(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern`` (``!`` is literal here)."""
    regex = compile_pattern(pattern)
    return regex.fullmatch(validate_path(path)) is not None


def path_sort_key(path: str) -> tuple[str, ...]:
    """Sort key ordering paths segment by segment (``a/b`` before ``a-b``)."""
    return tuple(validate_path(path).split("/"))


def _require_sequence(value: object, what: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise GlobError(f"{what} must be a sequence of strings, got {type(value).__name__}")
    return value


def select_paths(paths: Sequence[str], rules: Sequence[str]) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Rules are applied in order and the last matching rule wins: a plain rule
    selects a path, a ``!`` rule deselects it.  Paths matching no rule are
    not selected, so empty ``paths`` or ``rules`` select nothing.
    """
    compiled = [parse_rule(rule) for rule in _require_sequence(rules, "rules")]
    checked = {validate_path(path) for path in _require_sequence(paths, "paths")}
    selected: list[str] = []
    for path in checked:
        keep = False
        for rule in compiled:
            if rule.regex.fullmatch(path) is not None:
                keep = not rule.negated
        if keep:
            selected.append(path)
    return tuple(sorted(selected, key=path_sort_key))
