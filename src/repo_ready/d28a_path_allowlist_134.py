"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  Both are
normalized before use: ``"."`` and empty segments are dropped, and absolute
paths, Windows drive prefixes, backslashes, NUL characters and ``".."``
segments are rejected with :class:`PathAllowlistError`.

Patterns are matched one path segment at a time.  ``*``, ``?`` and ``[...]``
never cross ``/``; a segment that is exactly ``**`` matches zero or more
segments.  A file matches a pattern only when the whole path matches, so
``src/*.py`` does not match ``src/pkg/a.py``.  Use ``src/**`` to match a whole
subtree.

A path is allowed when it matches at least one allow pattern and no deny
pattern.  Deny patterns always win.  With no allow patterns nothing is allowed.

The module is stdlib-only and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "PathAllowlistError",
    "PathPolicy",
    "filter_paths",
    "glob_match",
    "is_path_allowed",
    "normalize_path",
    "normalize_pattern",
]

_RECURSIVE = "**"
_DRIVE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


class PathAllowlistError(ValueError):
    """Raised for malformed paths, malformed patterns or malformed policies."""


def _segments(value: str, *, what: str) -> tuple[str, ...]:
    """Validate the raw string and split it into normalized POSIX segments."""
    if not isinstance(value, str):
        raise PathAllowlistError(f"{what} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{what} {value!r} contains a NUL character")
    if "\\" in value:
        raise PathAllowlistError(
            f"{what} {value!r} contains a backslash; use POSIX '/' separators"
        )
    if value.startswith("/"):
        raise PathAllowlistError(f"{what} {value!r} is absolute; expected a repository-relative path")
    if len(value) >= 2 and value[1] == ":" and value[0] in _DRIVE_CHARS:
        raise PathAllowlistError(f"{what} {value!r} has a drive prefix; expected a repository-relative path")
    parts = [part for part in value.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathAllowlistError(f"{what} {value!r} contains '..' traversal")
    if not parts:
        raise PathAllowlistError(f"{what} {value!r} has no path segments")
    return tuple(parts)


def normalize_path(path: str) -> str:
    """Return the canonical POSIX form of a concrete repository-relative path.

    ``"./src//pkg/a.py"`` becomes ``"src/pkg/a.py"``.  Glob metacharacters are
    not allowed in concrete paths; use :func:`normalize_pattern` for patterns.
    """
    parts = _segments(path, what="path")
    return "/".join(parts)


def normalize_pattern(pattern: str) -> str:
    """Return the canonical POSIX form of a glob pattern.

    The same rules as :func:`normalize_path` apply.  ``"."`` is not a valid
    pattern; the repository root is expressed as ``"**"``.
    """
    parts = _segments(pattern, what="pattern")
    return "/".join(parts)


@lru_cache(maxsize=1024)
def _split_pattern(pattern: str) -> tuple[str, ...]:
    return tuple(pattern.split("/"))


def _match_segments(pats: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    """Recursive segment matcher with memo-free backtracking on ``**`` only."""
    if not pats:
        return not parts
    head, rest = pats[0], pats[1:]
    if head == _RECURSIVE:
        # Zero or more segments.
        for i in range(len(parts) + 1):
            if _match_segments(rest, parts[i:]):
                return True
        return False
    if not parts:
        return False
    return fnmatchcase(parts[0], head) and _match_segments(rest, parts[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return True when the whole normalized ``path`` matches ``pattern``.

    Both arguments are validated; malformed input raises
    :class:`PathAllowlistError`.
    """
    pat = normalize_pattern(pattern)
    concrete = normalize_path(path)
    return _match_segments(_split_pattern(pat), tuple(concrete.split("/")))


@dataclass(frozen=True)
class PathPolicy:
    """An immutable allow/deny policy.

    ``allow`` and ``deny`` hold normalized, sorted, de-duplicated patterns.
    Construction validates every entry and raises :class:`PathAllowlistError`
    for non-string, empty, absolute or traversing entries.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def is_allowed(self, path: str) -> bool:
        """Return True when ``path`` is allowed by this policy."""
        return is_path_allowed(path, self.allow, self.deny)


def _normalize_patterns(patterns: object, what: str) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise PathAllowlistError(f"{what} must be a sequence of patterns, not a single str")
    try:
        items = tuple(patterns)  # type: ignore[call-overload]
    except TypeError:
        raise PathAllowlistError(f"{what} must be a sequence of patterns") from None
    return tuple(sorted({normalize_pattern(item) for item in items}))


def is_path_allowed(
    path: str,
    allow: Iterable[str],
    deny: Iterable[str] = (),
) -> bool:
    """Return True when ``path`` matches an allow pattern and no deny pattern."""
    concrete = normalize_path(path)
    allow_patterns = _normalize_patterns(allow, "allow")
    deny_patterns = _normalize_patterns(deny, "deny")
    if any(glob_match(p, concrete) for p in deny_patterns):
        return False
    return any(glob_match(p, concrete) for p in allow_patterns)


def filter_paths(
    paths: Iterable[str],
    allow: Iterable[str],
    deny: Iterable[str] = (),
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths the policy allows.

    Every input path is validated, so one malformed entry raises
    :class:`PathAllowlistError` rather than being silently dropped.
    """
    if isinstance(paths, str):
        raise PathAllowlistError("paths must be an iterable of strings, not a single str")
    allow_patterns = _normalize_patterns(allow, "allow")
    deny_patterns = _normalize_patterns(deny, "deny")
    normalized = {normalize_path(p) for p in paths}
    return tuple(
        sorted(
            p
            for p in normalized
            if not any(glob_match(d, p) for d in deny_patterns)
            and any(glob_match(a, p) for a in allow_patterns)
        )
    )
