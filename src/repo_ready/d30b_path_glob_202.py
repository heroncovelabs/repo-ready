"""POSIX glob matching for relative repository paths (variant d30b-202).

Patterns are matched one ``/``-separated segment at a time:

* ``*`` matches any run of characters within a segment and ``?`` matches
  exactly one character; neither crosses ``/``.
* ``[...]`` is a POSIX bracket expression with ranges (``[a-z]``) and
  ``[!...]`` negation and ASCII character classes such as ``[[:digit:]]``.
  A ``]`` directly after ``[`` or ``[!`` is literal.
* A segment that is exactly ``**`` matches zero or more whole segments.
* ``\\x`` matches the character ``x`` literally.
* As in POSIX ``glob``, a leading ``.`` in a name is never matched by a
  wildcard or bracket expression; it must be written literally.  ``**``
  likewise never descends into segments starting with ``.``.

A :class:`GlobRule` is a pattern plus a negation flag; :meth:`GlobRule.parse`
reads the gitignore-style ``!pattern`` form.  :func:`select_paths` applies an
ordered rule list in which the last matching rule decides, and returns the
selected paths de-duplicated and sorted segment by segment.

Absolute paths, empty segments, ``.``/``..`` traversal segments, backslashes
and control characters are rejected in paths, and the same structural rules
apply to patterns.  Every validation failure raises :class:`GlobError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache, lru_cache

__all__ = [
    "GlobError",
    "GlobRule",
    "match_path",
    "select_paths",
    "validate_path",
]

_RECURSIVE = "**"
_NEGATION = "!"
_TRAVERSAL_SEGMENTS = frozenset({".", ".."})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# ASCII regex bodies for the POSIX character classes allowed in brackets.
_CHAR_CLASSES = {
    "alnum": "a-zA-Z0-9",
    "alpha": "a-zA-Z",
    "blank": " \\t",
    "digit": "0-9",
    "lower": "a-z",
    "punct": re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"),
    "space": " \\t\\n\\r\\f\\v",
    "upper": "A-Z",
    "xdigit": "0-9A-Fa-f",
}

# A compiled pattern is a tuple of per-segment regexes; None stands for ``**``.
_Parts = tuple[re.Pattern[str] | None, ...]


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise GlobError(f"{what} must not be empty")
    if _CONTROL_CHARS.search(value):
        raise GlobError(f"{what} must not contain control characters: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative: {value!r}")
    return value


def validate_path(path: object) -> tuple[str, ...]:
    """Validate a relative POSIX path and return its segments."""
    text = _check_text(path, "path")
    if "\\" in text:
        raise GlobError(f"path must not contain backslashes: {text!r}")
    segments = tuple(text.split("/"))
    for segment in segments:
        if not segment:
            raise GlobError(f"path must not contain empty segments: {text!r}")
        if segment in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"path must not contain traversal segments: {text!r}")
    return segments


def _translate_bracket(segment: str, start: int, pattern: str) -> tuple[str, int]:
    """Translate the bracket expression opening at ``segment[start]``.

    Returns the regex character class and the index just past the closing ``]``.
    """
    index = start + 1
    negated = index < len(segment) and segment[index] == "!"
    if negated:
        index += 1
    items: list[str] = []
    first = True
    while True:
        if index >= len(segment):
            raise GlobError(f"unterminated bracket expression in pattern: {pattern!r}")
        char = segment[index]
        if char == "]" and not first:
            break
        first = False
        if segment.startswith("[:", index):
            close = segment.find(":]", index + 2)
            name = segment[index + 2:close]
            if close < 0 or name not in _CHAR_CLASSES:
                raise GlobError(f"unknown character class in pattern: {pattern!r}")
            items.append(_CHAR_CLASSES[name])
            index = close + 2
            continue
        if char == "\\":
            index += 1
            if index >= len(segment):
                raise GlobError(f"trailing backslash in pattern: {pattern!r}")
            char = segment[index]
        low = char
        index += 1
        if index + 1 < len(segment) and segment[index] == "-" and segment[index + 1] != "]":
            index += 1
            high = segment[index]
            if high == "\\":
                index += 1
                if index >= len(segment):
                    raise GlobError(f"trailing backslash in pattern: {pattern!r}")
                high = segment[index]
            index += 1
            if ord(high) < ord(low):
                raise GlobError(f"reversed range {low}-{high} in pattern: {pattern!r}")
            items.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            items.append(re.escape(low))
    return f"[{'^' if negated else ''}{''.join(items)}]", index + 1


def _compile_segment(segment: str, pattern: str) -> re.Pattern[str]:
    if segment.startswith(".") or segment.startswith("\\."):
        regex = ""
    else:
        regex = r"(?!\.)"
    index = 0
    previous_star = False
    while index < len(segment):
        char = segment[index]
        is_star = char == "*"
        if is_star and previous_star:
            raise GlobError(f"'**' must be a whole path segment in pattern: {pattern!r}")
        if is_star:
            regex += "[^/]*"
            index += 1
        elif char == "?":
            regex += "[^/]"
            index += 1
        elif char == "[":
            translated, index = _translate_bracket(segment, index, pattern)
            regex += translated
        elif char == "\\":
            if index + 1 >= len(segment):
                raise GlobError(f"trailing backslash in pattern: {pattern!r}")
            regex += re.escape(segment[index + 1])
            index += 2
        else:
            regex += re.escape(char)
            index += 1
        previous_star = is_star
    return re.compile(regex)


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> _Parts:
    parts: list[re.Pattern[str] | None] = []
    for segment in pattern.split("/"):
        if not segment:
            raise GlobError(f"pattern must not contain empty segments: {pattern!r}")
        if segment.replace("\\", "") in _TRAVERSAL_SEGMENTS:
            raise GlobError(f"pattern must not contain traversal segments: {pattern!r}")
        if segment == _RECURSIVE:
            if not parts or parts[-1] is not None:
                parts.append(None)
        else:
            parts.append(_compile_segment(segment, pattern))
    return tuple(parts)


def _match_parts(parts: _Parts, names: tuple[str, ...]) -> bool:
    @cache
    def match_from(i: int, j: int) -> bool:
        if i == len(parts):
            return j == len(names)
        part = parts[i]
        if part is None:
            for k in range(j, len(names) + 1):
                if match_from(i + 1, k):
                    return True
                if k < len(names) and names[k].startswith("."):
                    return False
            return False
        return j < len(names) and part.fullmatch(names[j]) is not None and match_from(i + 1, j + 1)

    return match_from(0, 0)


def _validate_pattern(pattern: object) -> str:
    text = _check_text(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise GlobError(f"pattern must not start with '!' (escape it as '\\!'): {text!r}")
    _compile_pattern(text)
    return text


def match_path(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    text = _validate_pattern(pattern)
    return _match_parts(_compile_pattern(text), validate_path(path))


@dataclass(frozen=True)
class GlobRule:
    """A glob pattern that selects paths, or deselects them when ``negated``."""

    pattern: str
    negated: bool = False
    _parts: _Parts = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pattern = _validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise GlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        object.__setattr__(self, "_parts", _compile_pattern(pattern))

    @classmethod
    def parse(cls, text: str) -> GlobRule:
        """Parse a rule; a leading ``!`` marks it as negated."""
        _check_text(text, "rule")
        if text.startswith(_NEGATION):
            return cls(text[len(_NEGATION):], negated=True)
        return cls(text)

    def matches(self, path: str) -> bool:
        """Return whether ``path`` matches this rule's pattern (ignoring negation)."""
        return _match_parts(self._parts, validate_path(path))


def select_paths(
    rules: Sequence[str | GlobRule], paths: Iterable[str]
) -> tuple[str, ...]:
    """Return the paths selected by ``rules``, de-duplicated and sorted.

    Rules are applied in order and the last matching rule decides: a plain
    rule selects the path and a negated rule deselects it.  Paths that match
    no rule are not selected.  The result is sorted segment by segment (so a
    directory's contents stay grouped: ``a/b`` sorts before ``a-b``),
    independent of input order.
    """
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise GlobError("rules must be a sequence of rule strings or GlobRule objects")
    if isinstance(paths, (str, bytes)):
        raise GlobError("paths must be an iterable of path strings, not a single string")
    compiled: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            compiled.append(rule)
        elif isinstance(rule, str):
            compiled.append(GlobRule.parse(rule))
        else:
            raise GlobError(f"rule must be a string or GlobRule, got {type(rule).__name__}")

    selected: set[tuple[str, ...]] = set()
    for path in paths:
        names = validate_path(path)
        decision = False
        for rule in compiled:
            if _match_parts(rule._parts, names):
                decision = not rule.negated
        if decision:
            selected.add(names)
    return tuple("/".join(names) for names in sorted(selected))
