"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
permitted when it matches at least one ``allow`` pattern and no ``deny``
pattern; deny always wins, and an empty allowlist permits nothing.

Paths and patterns are normalized to POSIX form first: backslashes become
``/``, repeated slashes and ``.`` segments are dropped.  Absolute paths, drive
letters, NUL bytes and any ``..`` segment are rejected with
:class:`PathAllowlistError`, so a path can never escape the repository root.

Patterns are matched one segment at a time: ``*``, ``?`` and ``[...]`` never
cross ``/``, and a segment that is exactly ``**`` matches zero or more
segments.  Matching is case-sensitive on every platform.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

_RECURSIVE = "**"

REASON_ALLOWED = "allowed"
REASON_DENIED = "denied"
REASON_NOT_ALLOWED = "not-allowed"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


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
        raise PathAllowlistError(f"{kind} {value!r} must not contain a drive letter")
    segments = tuple(part for part in posix.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{kind} {value!r} must not contain '..' segments")
    if not segments:
        raise PathAllowlistError(f"{kind} {value!r} refers to the repository root")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path."""
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized the same way as paths."""
    return "/".join(_split(pattern, "pattern"))


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    return bool(path) and fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return whether normalized ``path`` matches glob ``pattern``."""
    return _match_segments(_split(pattern, "pattern"), _split(path, "path"))


def _normalize_patterns(patterns: Iterable[str], field: str) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)):
        raise PathAllowlistError(f"{field} must be a sequence of strings, not a single string")
    try:
        items = tuple(patterns)
    except TypeError:
        raise PathAllowlistError(f"{field} must be a sequence of strings") from None
    return tuple(sorted({normalize_pattern(item) for item in items}))


@dataclass(frozen=True)
class PathDecision:
    """The outcome of checking one path against a :class:`PathPolicy`.

    ``reason`` is one of ``"allowed"``, ``"denied"`` or ``"not-allowed"``;
    ``pattern`` is the first (in sorted order) pattern that decided it, or
    ``None`` when no allow pattern matched.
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

    def evaluate(self, path: str) -> PathDecision:
        """Decide whether ``path`` is permitted by this policy."""
        segments = _split(path, "path")
        normalized = "/".join(segments)
        for pattern in self.deny:
            if _match_segments(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, False, REASON_DENIED, pattern)
        for pattern in self.allow:
            if _match_segments(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, True, REASON_ALLOWED, pattern)
        return PathDecision(normalized, False, REASON_NOT_ALLOWED)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is permitted by this policy."""
        return self.evaluate(path).allowed


def _validated_paths(paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)):
        raise PathAllowlistError("paths must be an iterable of strings, not a single string")
    try:
        return tuple(paths)
    except TypeError:
        raise PathAllowlistError("paths must be an iterable of strings") from None


def evaluate_paths(paths: Iterable[str], policy: PathPolicy) -> tuple[PathDecision, ...]:
    """Return one decision per distinct normalized path, sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError("policy must be a PathPolicy")
    decisions = {}
    for path in _validated_paths(paths):
        decision = policy.evaluate(path)
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def filter_paths(paths: Iterable[str], policy: PathPolicy) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths ``policy`` permits."""
    return tuple(d.path for d in evaluate_paths(paths, policy) if d.allowed)
