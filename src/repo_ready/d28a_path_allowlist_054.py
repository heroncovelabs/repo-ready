"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  They are
normalized before use: redundant separators and ``.`` segments are removed,
and a trailing ``/`` is dropped.  Absolute paths, drive letters, backslashes,
NUL bytes, empty segments that cannot be normalized, and any ``..`` segment
are rejected with :class:`PathAllowlistError` instead of being resolved, so a
traversal attempt can never reach a path outside the repository.

Patterns are matched one segment at a time: ``*``, ``?`` and ``[...]`` never
cross ``/``.  A segment that is exactly ``**`` matches zero or more segments,
so ``src/**`` covers everything below ``src/`` and ``**/*.py`` covers every
Python file.  Matching is case-sensitive and must cover the whole path.

Decision rule: a path is allowed when at least one allow pattern matches it
and no deny pattern matches it.  An empty allow list allows nothing.

The module is pure: it uses only the standard library, has no I/O and no
global state.  Every function is deterministic and returns sorted tuples.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "PathAllowlistError",
    "PathDecision",
    "PathAllowlist",
    "normalize_path",
    "normalize_pattern",
    "match_pattern",
    "filter_paths",
]

_RECURSIVE = "**"
_PARENT = ".."
_CURRENT = "."
_GLOB_CHARS = frozenset("*?[")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


def _normalize(value: object, *, kind: str, allow_glob: bool) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} must not contain NUL bytes")
    if "\\" in value:
        raise PathAllowlistError(f"{kind} must use '/' separators, not backslashes: {value!r}")
    if value.startswith("/"):
        raise PathAllowlistError(f"{kind} must be relative, not absolute: {value!r}")
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        raise PathAllowlistError(f"{kind} must not start with a drive letter: {value!r}")

    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            raise PathAllowlistError(f"{kind} must not contain '..' segments: {value!r}")
        if not allow_glob and any(ch in _GLOB_CHARS for ch in segment):
            raise PathAllowlistError(f"{kind} must not contain glob characters: {value!r}")
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"{kind} must name at least one path segment: {value!r}")
    return "/".join(segments)


def normalize_path(path: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`PathAllowlistError` for non-strings, empty values, absolute
    paths, backslashes, drive letters, NUL bytes, ``..`` segments, and glob
    characters (a concrete file path cannot contain wildcards).
    """
    return _normalize(path, kind="path", allow_glob=False)


def normalize_pattern(pattern: str) -> str:
    """Return the canonical form of a glob pattern (same rules as paths, globs allowed)."""
    return _normalize(pattern, kind="pattern", allow_glob=True)


@lru_cache(maxsize=4096)
def _segment_match(pattern_segment: str, name: str) -> bool:
    return fnmatchcase(name, pattern_segment)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        # Zero or more segments: try every split point, shortest first.
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return _segment_match(head, path[0]) and _match_segments(rest, path[1:])


def match_pattern(pattern: str, path: str) -> bool:
    """Return True when the normalized ``path`` matches the glob ``pattern`` exactly."""
    pattern_parts = tuple(normalize_pattern(pattern).split("/"))
    path_parts = tuple(normalize_path(path).split("/"))
    return _match_segments(pattern_parts, path_parts)


@dataclass(frozen=True)
class PathDecision:
    """Outcome of checking one path against an allowlist."""

    path: str
    allowed: bool
    matched_allow: str | None = None
    matched_deny: str | None = None

    def __post_init__(self) -> None:
        if self.allowed and self.matched_deny is not None:
            raise PathAllowlistError("a denied path cannot be allowed")
        if self.allowed and self.matched_allow is None:
            raise PathAllowlistError("an allowed path must record the matching allow pattern")


@dataclass(frozen=True)
class PathAllowlist:
    """Immutable allow and deny glob lists.

    ``allow`` and ``deny`` are normalized to sorted, de-duplicated tuples when
    the object is built.  Invalid entries raise :class:`PathAllowlistError`.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def decide(self, path: str) -> PathDecision:
        """Return a :class:`PathDecision` explaining the outcome for ``path``."""
        normalized = normalize_path(path)
        deny_hit = _first_match(self.deny, normalized)
        if deny_hit is not None:
            return PathDecision(normalized, False, None, deny_hit)
        allow_hit = _first_match(self.allow, normalized)
        if allow_hit is None:
            return PathDecision(normalized, False, None, None)
        return PathDecision(normalized, True, allow_hit, None)

    def is_allowed(self, path: str) -> bool:
        """Return True when ``path`` is covered by an allow pattern and no deny pattern."""
        return self.decide(path).allowed


def _normalize_patterns(patterns: object, field: str) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise PathAllowlistError(f"{field} must be a sequence of pattern strings, not a string")
    try:
        items = tuple(patterns)  # type: ignore[call-overload]
    except TypeError:
        raise PathAllowlistError(f"{field} must be a sequence of pattern strings") from None
    return tuple(sorted({normalize_pattern(item) for item in items}))


def _first_match(patterns: tuple[str, ...], path: str) -> str | None:
    parts = tuple(path.split("/"))
    for pattern in patterns:
        if _match_segments(tuple(pattern.split("/")), parts):
            return pattern
    return None


def filter_paths(paths: Iterable[str], allowlist: PathAllowlist) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``allowlist`` allows.

    Malformed entries raise :class:`PathAllowlistError` rather than being
    silently dropped.  A non-iterable or string ``paths`` argument is rejected.
    """
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError("allowlist must be a PathAllowlist instance")
    if isinstance(paths, str):
        raise PathAllowlistError("paths must be an iterable of strings, not a string")
    try:
        items = tuple(paths)
    except TypeError:
        raise PathAllowlistError("paths must be an iterable of strings") from None
    allowed = {normalize_path(item) for item in items if allowlist.is_allowed(item)}
    return tuple(sorted(allowed))
