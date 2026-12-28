"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
permitted when it matches at least one ``allow`` pattern and no ``deny``
pattern: deny always wins, and an empty allowlist permits nothing.

Paths and patterns are normalized to POSIX form first: backslashes become
``/`` and empty or ``.`` segments are dropped.  Absolute paths, Windows drives,
``..`` segments and NUL characters are rejected with
:class:`PathAllowlistError`.

Patterns are matched one segment at a time with :func:`fnmatch.fnmatchcase`,
so ``*``, ``?`` and ``[...]`` never cross ``/``.  A segment that is exactly
``**`` matches zero or more segments, and a trailing ``/`` is shorthand for
``/**`` (the whole subtree).  Matching is case-sensitive and has no side
effects.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import PurePosixPath, PureWindowsPath

_RECURSIVE = "**"

ALLOWED = "allowed"
DENIED = "denied"
NOT_ALLOWED = "not-allowed"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome of checking one path against a :class:`PathPolicy`.

    ``reason`` is :data:`ALLOWED`, :data:`DENIED` (a deny pattern matched) or
    :data:`NOT_ALLOWED` (no allow pattern matched).  ``pattern`` is the first
    matching pattern in sorted order, or ``None`` for :data:`NOT_ALLOWED`.
    """

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


@dataclass(frozen=True)
class PathPolicy:
    """Allow and deny glob patterns.

    Patterns are normalized to sorted, de-duplicated tuples at construction
    time; invalid values raise :class:`PathAllowlistError`.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def decide(self, path: str) -> PathDecision:
        """Return the :class:`PathDecision` for ``path``."""
        normalized = normalize_path(path)
        denied_by = _first_match(normalized, self.deny)
        if denied_by is not None:
            return PathDecision(normalized, False, DENIED, denied_by)
        allowed_by = _first_match(normalized, self.allow)
        if allowed_by is not None:
            return PathDecision(normalized, True, ALLOWED, allowed_by)
        return PathDecision(normalized, False, NOT_ALLOWED)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is permitted by this policy."""
        return self.decide(path).allowed


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX file path.

    Raises :class:`PathAllowlistError` for non-strings, empty paths, the
    repository root, absolute paths, ``..`` segments and NUL characters.
    """
    parts = _split(path, "path")
    if not parts:
        raise PathAllowlistError(f"path must name a file, got {path!r}")
    return "/".join(parts)


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized like :func:`normalize_path`.

    A trailing ``/`` becomes ``/**``.  ``**`` must be a whole segment.
    """
    parts = _split(pattern, "pattern")
    if pattern.rstrip().endswith(("/", "\\")):
        parts.append(_RECURSIVE)
    if not parts:
        raise PathAllowlistError(f"pattern must not be empty, got {pattern!r}")
    for part in parts:
        if _RECURSIVE in part and part != _RECURSIVE:
            raise PathAllowlistError(
                f"'**' must be a whole path segment in pattern {pattern!r}"
            )
    return "/".join(parts)


def match_pattern(path: str, pattern: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    return _match(
        tuple(normalize_path(path).split("/")),
        tuple(normalize_pattern(pattern).split("/")),
    )


def evaluate_paths(paths: Iterable[str], policy: PathPolicy) -> tuple[PathDecision, ...]:
    """Return one decision per distinct normalized path, sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError(
            f"policy must be a PathPolicy, got {type(policy).__name__}"
        )
    normalized = {normalize_path(path) for path in _as_strings(paths, "paths")}
    return tuple(policy.decide(path) for path in sorted(normalized))


def filter_allowed(paths: Iterable[str], policy: PathPolicy) -> tuple[str, ...]:
    """Return the sorted, distinct normalized paths that ``policy`` permits."""
    return tuple(d.path for d in evaluate_paths(paths, policy) if d.allowed)


def _split(value: str, kind: str) -> list[str]:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} must not contain NUL characters: {value!r}")
    text = value.strip().replace("\\", "/")
    if not text:
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise PathAllowlistError(f"{kind} must be repository-relative: {value!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathAllowlistError(f"{kind} must not escape the repository: {value!r}")
    return parts


def _as_strings(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise PathAllowlistError(f"{name} must be an iterable of strings, not a string")
    try:
        return tuple(values)
    except TypeError:
        raise PathAllowlistError(
            f"{name} must be an iterable of strings, got {type(values).__name__}"
        ) from None


def _normalize_patterns(patterns: Iterable[str], name: str) -> tuple[str, ...]:
    return tuple(sorted({normalize_pattern(p) for p in _as_strings(patterns, name)}))


def _first_match(path: str, patterns: tuple[str, ...]) -> str | None:
    segments = tuple(path.split("/"))
    for pattern in patterns:
        if _match(segments, tuple(pattern.split("/"))):
            return pattern
    return None


def _match(path: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match_from(i: int, j: int) -> bool:
        if j == len(pattern):
            return i == len(path)
        if pattern[j] == _RECURSIVE:
            # "**" either matches nothing more or absorbs one more segment.
            return match_from(i, j + 1) or (i < len(path) and match_from(i + 1, j))
        return (
            i < len(path)
            and fnmatchcase(path[i], pattern[j])
            and match_from(i + 1, j + 1)
        )

    return match_from(0, 0)
