"""POSIX path glob matching with ``**`` support, negation and strict validation.

Variant d29a-212.  Standard library only.

Pattern and path syntax
-----------------------
* Paths are relative POSIX paths (``a/b/c.txt``).  Absolute paths, empty
  segments, ``.``/``..`` segments, backslashes and NUL characters are rejected
  with :class:`PathGlobError`, so ``..`` traversal can never be matched.
* ``*``, ``?`` and ``[...]`` match inside a single segment and never cross
  ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* A rule starting with ``!`` is a negation.  Rules are evaluated in order and
  the last rule that matches a path decides whether it is selected, so a later
  ``!`` rule removes paths an earlier rule added (and a later positive rule
  re-adds them).  Paths that no rule matches are not selected.

Results are always de-duplicated and sorted by code point, so output does not
depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathGlobError",
    "GlobRule",
    "parse_rule",
    "validate_pattern",
    "validate_path",
    "match_path",
    "select_paths",
]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"


class PathGlobError(ValueError):
    """Raised when a pattern, rule or path is malformed."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.pattern) is not str:
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if type(self.negated) is not bool:
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    if "\\" in value:
        raise PathGlobError(f"{what} must use '/' separators only: {value!r}")
    if value.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative, not absolute: {value!r}")
    return value


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob, else raise.

    Raises :class:`TypeError` for non-``str`` input and
    :class:`PathGlobError` for empty, absolute, malformed or traversing
    patterns.  A pattern must not start with ``!``; use :func:`parse_rule`
    for negated rules.
    """
    text = _check_text(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not start with '!': {text!r}")
    for segment in text.split(_SEPARATOR):
        if segment == "":
            raise PathGlobError(f"pattern has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"pattern must not contain {segment!r} segments: {text!r}")
    return text


def validate_path(path: object) -> str:
    """Return ``path`` if it is a relative, normalised POSIX path, else raise.

    Raises :class:`TypeError` for non-``str`` input and
    :class:`PathGlobError` for empty, absolute, traversing or otherwise
    malformed paths.
    """
    text = _check_text(path, "path")
    for segment in text.split(_SEPARATOR):
        if segment == "":
            raise PathGlobError(f"path has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"path must not contain {segment!r} segments: {text!r}")
    return text


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if type(text) is not str:
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobRule(pattern=body, negated=negated)


def _segment_matches(pattern: str, segment: str) -> bool:
    # Segments never contain "/", so fnmatch cannot cross a separator.
    return fnmatchcase(segment, pattern)


def _match_segments(patterns: Sequence[str], segments: Sequence[str]) -> bool:
    """Dynamic programme over (pattern index, segment index)."""
    n_pat = len(patterns)
    n_seg = len(segments)
    # later[j] == True when patterns[i+1:] matches segments[j:].
    later = [False] * (n_seg + 1)
    later[n_seg] = True
    for i in range(n_pat - 1, -1, -1):
        pattern = patterns[i]
        current = [False] * (n_seg + 1)
        if pattern == _RECURSIVE:
            # Zero segments (later[j]) or consume one segment and stay on "**".
            for j in range(n_seg, -1, -1):
                current[j] = later[j] or (j < n_seg and current[j + 1])
        else:
            for j in range(n_seg):
                current[j] = _segment_matches(pattern, segments[j]) and later[j + 1]
        later = current
    return later[0]


def match_path(pattern: str, path: str) -> bool:
    """Return True when the relative ``path`` matches the glob ``pattern``."""
    patterns = validate_pattern(pattern).split(_SEPARATOR)
    segments = validate_path(path).split(_SEPARATOR)
    return _match_segments(patterns, segments)


def _coerce_rules(rules: object) -> list[GlobRule]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    parsed: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            parsed.append(item)
        elif type(item) is str:
            parsed.append(parse_rule(item))
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(item).__name__}")
    return parsed


def select_paths(rules: Sequence[object], paths: Iterable[object]) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by ``rules``.

    ``rules`` is a list/tuple of ``str`` (``"pat"`` / ``"!pat"``) or
    :class:`GlobRule` values.  Rules are applied in order; the last matching
    rule decides a path.  Every path is validated, even one no rule matches.
    """
    parsed = _coerce_rules(rules)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError(f"paths must be an iterable of str, not {type(paths).__name__}")
    selected: set[str] = set()
    for raw in paths:
        path = validate_path(raw)
        segments = path.split(_SEPARATOR)
        decision = False
        for rule in parsed:
            if _match_segments(rule.pattern.split(_SEPARATOR), segments):
                decision = not rule.negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected))
