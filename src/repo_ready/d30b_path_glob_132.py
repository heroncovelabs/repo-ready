"""POSIX-style path glob matching with ``**``, negation and deterministic output.

Paths and patterns are relative, ``/``-separated and free of traversal:

* A path is a non-empty sequence of non-empty segments joined by ``/``.
  It may not start or end with ``/``, contain ``//``, contain a ``.`` or
  ``..`` segment, contain a backslash, NUL or other control character, or
  exceed :data:`MAX_LENGTH` characters.
* A pattern uses the same structure, but each segment may use ``*``, ``?``
  and ``[...]`` (as in :mod:`fnmatch`, never crossing ``/``).  A segment that
  is exactly ``**`` matches zero or more whole path segments.

A rule is a pattern, optionally prefixed with ``!`` to negate it.
:func:`path_glob` applies rules in order, gitignore style: a path is selected
when the *last* rule matching it is positive.  Paths matched by no rule are not
selected, so a list with only negated rules selects nothing.

Errors:

* :class:`GlobError` (a :class:`ValueError`) for malformed patterns, paths and
  rules, including unpaired surrogates and out-of-range lengths.
* :class:`TypeError` when an argument has the wrong Python type.  ``str``,
  ``bytes`` and mappings are never accepted as collections of rules or paths.

The module is stdlib-only and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "MAX_LENGTH",
    "GlobError",
    "GlobRule",
    "match_path",
    "parse_rule",
    "path_glob",
]

MAX_LENGTH = 4096
"""Maximum length, in characters, of a single pattern, rule or path."""

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\\")


class GlobError(ValueError):
    """Raised for malformed patterns, rules or paths."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern with a negation flag.

    ``pattern`` is stored without the ``!`` prefix; ``negated`` says whether
    matching paths are excluded.  Construction validates both fields.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"GlobRule.pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"GlobRule.negated must be bool, not {type(self.negated).__name__}")
        _validate_pattern(self.pattern)


def _check_text(value: object, label: str) -> str:
    """Return ``value`` if it is a well-formed, bounded text value."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, not {type(value).__name__}")
    if not value:
        raise GlobError(f"{label} must not be empty")
    if len(value) > MAX_LENGTH:
        raise GlobError(f"{label} exceeds {MAX_LENGTH} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise GlobError(f"{label} is not valid Unicode text") from exc
    for char in value:
        if char in _FORBIDDEN_CHARS or ord(char) < 0x20 or ord(char) == 0x7F:
            raise GlobError(f"{label} contains a forbidden character: {char!r}")
    return value


def _split_segments(text: str, label: str) -> tuple[str, ...]:
    """Split a validated relative POSIX path, rejecting empty and dot segments."""
    if text.startswith(_SEPARATOR):
        raise GlobError(f"{label} must be relative, not absolute: {text!r}")
    if text.endswith(_SEPARATOR):
        raise GlobError(f"{label} must not end with '/': {text!r}")
    segments = tuple(text.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise GlobError(f"{label} contains an empty segment: {text!r}")
        if segment in (".", ".."):
            raise GlobError(f"{label} contains a '{segment}' segment: {text!r}")
    return segments


def _validate_pattern(text: str) -> tuple[str, ...]:
    """Validate a positive pattern and return its segments."""
    _check_text(text, "pattern")
    if text.startswith(_NEGATION):
        raise GlobError(f"pattern must not start with '!'; use parse_rule: {text!r}")
    return _split_segments(text, "pattern")


def _validate_path(text: str) -> tuple[str, ...]:
    """Validate a concrete path and return its segments."""
    _check_text(text, "path")
    return _split_segments(text, "path")


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`, honouring a leading ``!``."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    return GlobRule(pattern=body, negated=negated)


def _match_segments(pattern: tuple[str, ...], segments: tuple[str, ...]) -> bool:
    """Match validated pattern segments against path segments.

    Works on the set of reachable path offsets, one pattern segment at a time,
    so the cost is O(len(pattern) * len(segments)) and recursion depth is fixed.
    """
    count = len(segments)
    reachable = {0}
    for part in pattern:
        if part == _RECURSIVE:
            reachable = set(range(min(reachable), count + 1))
        else:
            reachable = {
                offset + 1
                for offset in reachable
                if offset < count and fnmatchcase(segments[offset], part)
            }
        if not reachable:
            return False
    return count in reachable


def match_path(pattern: str, path: str) -> bool:
    """Return whether the plain (non-negated) ``pattern`` matches ``path``."""
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be str, not {type(pattern).__name__}")
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    pattern_segments = _validate_pattern(pattern)
    path_segments = _validate_path(path)
    return _match_segments(pattern_segments, path_segments)


def _as_rules(rules: object) -> tuple[tuple[bool, tuple[str, ...]], ...]:
    """Validate ``rules`` and return ``(negated, pattern_segments)`` pairs."""
    if not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    compiled: list[tuple[bool, tuple[str, ...]]] = []
    for item in rules:
        if isinstance(item, str):
            item = parse_rule(item)
        elif not isinstance(item, GlobRule):
            raise TypeError(f"each rule must be str or GlobRule, not {type(item).__name__}")
        compiled.append((item.negated, _validate_pattern(item.pattern)))
    return tuple(compiled)


def _as_paths(paths: object) -> Iterable[object]:
    """Reject bare strings, bytes and mappings, which are not path collections."""
    if isinstance(paths, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"paths must be an iterable of str, not {type(paths).__name__}")
    if not isinstance(paths, Iterable):
        raise TypeError(f"paths must be iterable, not {type(paths).__name__}")
    return paths


def path_glob(rules: Sequence[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    ``rules`` is a list or tuple whose items are ``str`` (parsed with
    :func:`parse_rule`) or :class:`GlobRule`.  Rules apply in order and the last
    matching rule decides; unmatched paths are not selected.  ``paths`` is any
    iterable of ``str`` other than a bare string.  Every rule and path is
    validated, including ones that cannot change the result.

    Raises :class:`TypeError` for wrong argument types and :class:`GlobError`
    for malformed rules or paths.
    """
    compiled_rules = _as_rules(rules)
    selected: set[str] = set()
    for item in _as_paths(paths):
        if not isinstance(item, str):
            raise TypeError(f"each path must be str, not {type(item).__name__}")
        segments = _validate_path(item)
        verdict = False
        for negated, pattern_segments in compiled_rules:
            if _match_segments(pattern_segments, segments):
                verdict = not negated
        if verdict:
            selected.add(item)
    return tuple(sorted(selected))
