"""Stdlib-only POSIX glob matching for repository-relative paths (variant d29a-132).

Patterns and paths are relative POSIX paths written with ``/`` separators.

* ``*``, ``?`` and ``[...]`` match within one path segment and never cross ``/``.
* A segment that is exactly ``**`` matches zero or more whole segments.
* Wildcards do not match a leading ``.`` at the start of a segment (POSIX
  shell rule); a literal leading ``.`` in the pattern must be written out.
* A pattern starting with ``!`` is a negation.  :func:`select_paths` applies
  the patterns in order, gitignore style: the last pattern that matches a path
  decides whether it is selected, and a path matched by no positive pattern is
  not selected.

Rejected input raises :class:`GlobError` (a :class:`ValueError`) for bad
values and :class:`TypeError` for arguments of the wrong Python type.  Absolute
paths, empty segments, ``.`` and ``..`` segments (traversal), backslashes,
control characters and unencodable text are all rejected, in patterns and in
paths alike.  Results are always sorted by code point and de-duplicated.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = ["GlobError", "GlobPattern", "match_glob", "select_paths", "validate_path"]

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"
_FORBIDDEN_CHARS = frozenset("\\")


class GlobError(ValueError):
    """Raised for malformed patterns or paths."""


def _check_text(value: str, kind: str) -> None:
    """Reject text that cannot be a POSIX relative path component sequence."""
    if not value:
        raise GlobError(f"{kind} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise GlobError(f"{kind} is not encodable as UTF-8: {value!r}") from exc
    for char in value:
        if ord(char) < 32 or ord(char) == 127:
            raise GlobError(f"{kind} contains a control character: {value!r}")
        if char in _FORBIDDEN_CHARS:
            raise GlobError(f"{kind} must use '/' separators, not backslashes: {value!r}")


def _check_segments(body: str, raw: str, kind: str) -> tuple[str, ...]:
    """Split ``body`` into segments, rejecting absolute, empty and traversal segments."""
    if body.startswith(_SEPARATOR):
        raise GlobError(f"{kind} must be relative, not absolute: {raw!r}")
    segments = tuple(body.split(_SEPARATOR))
    for segment in segments:
        if segment == "":
            raise GlobError(f"{kind} has an empty segment: {raw!r}")
        if segment in (".", ".."):
            raise GlobError(f"{kind} must not contain '{segment}' segments: {raw!r}")
    return segments


def validate_path(path: str) -> tuple[str, ...]:
    """Validate a repository-relative path and return its segments.

    Raises :class:`TypeError` if ``path`` is not a ``str`` and :class:`GlobError`
    if it is empty, absolute, traverses upward, or is otherwise malformed.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, not {type(path).__name__}")
    _check_text(path, "path")
    return _check_segments(path, path, "path")


@dataclass(frozen=True)
class GlobPattern:
    """A validated glob pattern.

    ``text`` is the pattern as written, including any leading ``!``.  The
    fields ``negated``, ``body`` and ``segments`` are derived from it.
    """

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"pattern must be a str, not {type(self.text).__name__}")
        _check_text(self.text, "pattern")
        # Validate the body eagerly so that a malformed pattern fails at construction.
        _ = self.segments

    @property
    def negated(self) -> bool:
        """True when the pattern starts with ``!``."""
        return self.text.startswith(_NEGATION)

    @property
    def body(self) -> str:
        """The pattern without its leading ``!``."""
        body = self.text[1:] if self.negated else self.text
        if body == "":
            raise GlobError(f"pattern has no body after '!': {self.text!r}")
        return body

    @property
    def segments(self) -> tuple[str, ...]:
        """The pattern body split into path segments."""
        return _check_segments(self.body, self.text, "pattern")

    def matches(self, path: str) -> bool:
        """Return True if the body of this pattern matches ``path``.

        Negation is not applied here; see :func:`select_paths`.
        """
        return _segments_match(self.segments, validate_path(path))


def _segment_matches(pattern_segment: str, name: str) -> bool:
    if name.startswith(".") and not pattern_segment.startswith("."):
        return False
    return fnmatchcase(name, pattern_segment)


def _segments_match(pattern: Sequence[str], names: Sequence[str]) -> bool:
    """Match pattern segments against path segments without recursion.

    ``table[j]`` holds whether ``pattern[i:]`` matches ``names[j:]``; it is
    filled from the end so that recursive ``**`` cannot exhaust the stack.
    """
    count = len(names)
    next_row = [j == count for j in range(count + 1)]
    for i in range(len(pattern) - 1, -1, -1):
        seg = pattern[i]
        row = [False] * (count + 1)
        if seg == _RECURSIVE:
            for j in range(count, -1, -1):
                skip = next_row[j]
                consume = j < count and not names[j].startswith(".") and row[j + 1]
                row[j] = skip or consume
        else:
            for j in range(count):
                row[j] = _segment_matches(seg, names[j]) and next_row[j + 1]
        next_row = row
    return next_row[0]


def match_glob(pattern: str, path: str) -> bool:
    """Return True if the body of ``pattern`` matches ``path``.

    A leading ``!`` marks negation and is not applied here: the body after it
    is matched and the result is not inverted.  Use :func:`select_paths` to
    apply negation rules.
    """
    return GlobPattern(pattern).matches(path)


def select_paths(patterns: Iterable[str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``patterns``.

    Patterns are applied in order.  For each path, the last pattern that
    matches decides: a positive pattern selects it and a ``!`` pattern drops
    it.  Paths matched by no pattern are not selected.  Every pattern and every
    path is validated, even if it cannot change the result.

    ``patterns`` and ``paths`` must be lists, tuples or other non-string
    iterables of ``str``; a bare ``str`` raises :class:`TypeError`.
    """
    globs = _compile_all(patterns, "patterns")
    checked = [(path, validate_path(path)) for path in _collect(paths, "paths")]
    selected: set[str] = set()
    for path, segments in checked:
        decision = False
        for glob in globs:
            if _segments_match(glob.segments, segments):
                decision = not glob.negated
        if decision:
            selected.add(path)
    return tuple(sorted(selected))


def _collect(values: Iterable[str], kind: str) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{kind} must be an iterable of str, not a single {type(values).__name__}")
    try:
        items = list(values)
    except TypeError as exc:
        raise TypeError(f"{kind} must be an iterable of str") from exc
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{kind} entries must be str, not {type(item).__name__}")
    return items


def _compile_all(patterns: Iterable[str], kind: str) -> list[GlobPattern]:
    return [GlobPattern(text) for text in _collect(patterns, kind)]
