"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  Paths and
patterns are normalized to POSIX form first: backslashes become ``/``, empty
and ``.`` segments are dropped, and absolute paths, drive letters, NUL bytes
and ``..`` segments are rejected with :class:`PathAllowlistError`.

Patterns are matched one path segment at a time, so ``*``, ``?`` and
``[...]`` never cross ``/``; a segment that is exactly ``**`` matches zero or
more segments.  A path is allowed when it matches at least one ``allow``
pattern and no ``deny`` pattern (deny always wins).  An empty allowlist
allows nothing.

All functions are pure and their results are deterministic: patterns are
stored sorted and de-duplicated, the reported pattern is the first matching
one in that order, and batch results are sorted by normalized path.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "ALLOWED",
    "DENIED",
    "NOT_ALLOWED",
    "PathAllowlistError",
    "PathDecision",
    "PathPolicy",
    "evaluate",
    "evaluate_all",
    "filter_paths",
    "is_allowed",
    "match_pattern",
    "normalize_path",
    "normalize_pattern",
]

ALLOWED = "allowed"
DENIED = "denied"
NOT_ALLOWED = "not-allowed"

_RECURSIVE = "**"
_DRIVE = re.compile(r"^[A-Za-z]:")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


def _split(value: object, kind: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} {value!r} contains a NUL byte")
    posix = value.replace("\\", "/")
    if posix.startswith("/") or _DRIVE.match(posix):
        raise PathAllowlistError(f"{kind} {value!r} must be relative, not absolute")
    segments = tuple(part for part in posix.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{kind} {value!r} must not contain '..' traversal")
    if not segments:
        raise PathAllowlistError(f"{kind} {value!r} does not name anything inside the repository")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized POSIX repository-relative path."""
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized like a path; ``**`` runs are collapsed."""
    collapsed: list[str] = []
    for segment in _split(pattern, "pattern"):
        if segment == _RECURSIVE and collapsed and collapsed[-1] == _RECURSIVE:
            continue
        collapsed.append(segment)
    return "/".join(collapsed)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    # reachable[j] is True when pattern[:i] can consume exactly path[:j].
    reachable = [True] + [False] * len(path)
    for segment in pattern:
        if segment == _RECURSIVE:
            for j in range(1, len(reachable)):
                reachable[j] = reachable[j] or reachable[j - 1]
        else:
            reachable = [False] + [
                reachable[j] and fnmatchcase(path[j], segment) for j in range(len(path))
            ]
    return reachable[-1]


def match_pattern(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern`` (both normalized first)."""
    return _match_segments(
        tuple(normalize_pattern(pattern).split("/")), tuple(normalize_path(path).split("/"))
    )


def _normalize_patterns(patterns: object, field: str) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise PathAllowlistError(f"{field} must be a sequence of pattern strings")
    normalized = set()
    for index, pattern in enumerate(patterns):
        try:
            normalized.add(normalize_pattern(pattern))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"{field}[{index}]: {exc}") from None
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class PathPolicy:
    """Allow and deny glob patterns, stored normalized, sorted and de-duplicated."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome for one path.

    ``reason`` is :data:`ALLOWED`, :data:`DENIED` or :data:`NOT_ALLOWED`;
    ``pattern`` is the deciding pattern, or ``None`` when nothing matched.
    """

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


def _first_match(patterns: tuple[str, ...], segments: tuple[str, ...]) -> str | None:
    for pattern in patterns:
        if _match_segments(tuple(pattern.split("/")), segments):
            return pattern
    return None


def _check_policy(policy: object) -> None:
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError(f"policy must be a PathPolicy, got {type(policy).__name__}")


def _evaluate(policy: PathPolicy, path: str) -> PathDecision:
    normalized = normalize_path(path)
    segments = tuple(normalized.split("/"))
    denied_by = _first_match(policy.deny, segments)
    if denied_by is not None:
        return PathDecision(normalized, False, DENIED, denied_by)
    allowed_by = _first_match(policy.allow, segments)
    if allowed_by is not None:
        return PathDecision(normalized, True, ALLOWED, allowed_by)
    return PathDecision(normalized, False, NOT_ALLOWED)


def evaluate(policy: PathPolicy, path: str) -> PathDecision:
    """Decide whether ``path`` is permitted by ``policy``."""
    _check_policy(policy)
    return _evaluate(policy, path)


def is_allowed(policy: PathPolicy, path: str) -> bool:
    """Return whether ``path`` is permitted by ``policy``."""
    return evaluate(policy, path).allowed


def evaluate_all(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate every path; results are de-duplicated and sorted by normalized path."""
    _check_policy(policy)
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be a sequence of path strings")
    decisions: dict[str, PathDecision] = {}
    for index, path in enumerate(paths):
        try:
            decision = _evaluate(policy, path)
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"paths[{index}]: {exc}") from None
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``policy`` allows."""
    return tuple(decision.path for decision in evaluate_all(policy, paths) if decision.allowed)
