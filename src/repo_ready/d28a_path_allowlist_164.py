"""Match repository-relative file paths against glob allow- and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  Paths and
patterns are normalized to POSIX form first: backslashes become ``/``,
repeated slashes and ``.`` segments are dropped, and a trailing ``/`` is
ignored.  Absolute paths, drive-letter paths, NUL bytes and any ``..``
segment are rejected with :class:`PathAllowlistError`, so a path can never
escape the repository root.

Patterns are matched one segment at a time: ``*``, ``?`` and ``[...]`` never
cross ``/`` and a segment that is exactly ``**`` matches zero or more
segments.  Matching is case-sensitive.  A path is allowed only when it
matches at least one allow pattern and no deny pattern; deny always wins and
an empty allowlist allows nothing.

The module is pure: nothing touches the filesystem and every result is
returned in sorted order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

_RECURSIVE = "**"

ALLOWED = "allowed"
DENIED = "denied"
UNLISTED = "unlisted"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policy records."""


def _split(value: object, kind: str) -> tuple[str, ...]:
    """Validate ``value`` and return its normalized POSIX segments."""
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} {value!r} contains a NUL byte")
    posix = value.replace("\\", "/")
    if posix.startswith("/"):
        raise PathAllowlistError(f"{kind} {value!r} must be relative, not absolute")
    if len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha():
        raise PathAllowlistError(f"{kind} {value!r} must not start with a drive letter")
    segments = tuple(part for part in posix.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{kind} {value!r} must not contain '..' segments")
    if not segments:
        raise PathAllowlistError(f"{kind} {value!r} does not name anything below the root")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    >>> normalize_path("./src\\\\pkg//mod.py")
    'src/pkg/mod.py'
    """
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized like a path, with ``**`` checks.

    ``**`` is only meaningful as a whole segment, so ``a**`` is rejected
    rather than silently treated as ``a*``.
    """
    segments = _split(pattern, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathAllowlistError(
                f"pattern {pattern!r}: '**' must be a whole path segment"
            )
    return "/".join(segments)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    return bool(path) and fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def match_pattern(pattern: str, path: str) -> bool:
    """Return whether normalized ``path`` matches glob ``pattern``."""
    return _match_segments(
        tuple(normalize_pattern(pattern).split("/")),
        tuple(normalize_path(path).split("/")),
    )


def _normalize_patterns(patterns: object, field: str) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise PathAllowlistError(f"{field} must be a sequence of pattern strings")
    return tuple(sorted({normalize_pattern(pattern) for pattern in patterns}))


@dataclass(frozen=True)
class MatchResult:
    """Outcome of checking one path against a :class:`PathPolicy`.

    ``reason`` is ``"allowed"``, ``"denied"`` or ``"unlisted"``; ``pattern``
    is the deciding pattern, or ``None`` when no allow pattern matched.
    """

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


@dataclass(frozen=True)
class PathPolicy:
    """Glob allowlist and denylist for repository-relative paths.

    Patterns are normalized, de-duplicated and sorted at construction time;
    invalid values raise :class:`PathAllowlistError`.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def evaluate(self, path: str) -> MatchResult:
        """Classify ``path``; the first matching pattern in sorted order decides."""
        normalized = normalize_path(path)
        for pattern in self.deny:
            if match_pattern(pattern, normalized):
                return MatchResult(normalized, False, DENIED, pattern)
        for pattern in self.allow:
            if match_pattern(pattern, normalized):
                return MatchResult(normalized, True, ALLOWED, pattern)
        return MatchResult(normalized, False, UNLISTED)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is allowed by this policy."""
        return self.evaluate(path).allowed


def _normalize_paths(paths: object) -> list[str]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be a sequence of path strings")
    return sorted({normalize_path(path) for path in paths})


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[MatchResult, ...]:
    """Evaluate every distinct normalized path, sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError("policy must be a PathPolicy")
    return tuple(policy.evaluate(path) for path in _normalize_paths(paths))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct normalized paths ``policy`` allows, sorted."""
    return tuple(result.path for result in evaluate_paths(policy, paths) if result.allowed)
