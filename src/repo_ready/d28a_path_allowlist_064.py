"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
allowed when it matches at least one ``allow`` pattern and no ``deny``
pattern; deny always wins, and an empty allowlist allows nothing.

Paths are normalized to POSIX form before matching: backslashes become ``/``,
``.`` and empty segments are dropped, and a trailing ``/`` is removed.  Paths
that are absolute, carry a drive letter, contain NUL, or use ``..`` to
traverse are rejected with :class:`PathAllowlistError`.

Patterns are matched one segment at a time with :func:`fnmatch.fnmatchcase`,
so ``*``, ``?`` and ``[...]`` never cross ``/``; a segment that is exactly
``**`` matches zero or more segments.  Matching is case-sensitive.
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
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} {value!r} contains a NUL character")
    text = value.replace("\\", "/")
    if text.startswith("/"):
        raise PathAllowlistError(f"{kind} {value!r} must be relative, not absolute")
    if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
        raise PathAllowlistError(f"{kind} {value!r} must not include a drive letter")
    segments = tuple(segment for segment in text.split("/") if segment not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{kind} {value!r} must not traverse with '..'")
    if not segments:
        raise PathAllowlistError(f"{kind} {value!r} is empty after normalization")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path."""
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized like :func:`normalize_path`."""
    return "/".join(_split(pattern, "pattern"))


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    return bool(path) and fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def match_pattern(pattern: str, path: str) -> bool:
    """Return whether normalized ``path`` matches glob ``pattern``."""
    return _match_segments(_split(pattern, "pattern"), _split(path, "path"))


def _normalize_patterns(patterns: object, field: str) -> tuple[str, ...]:
    if isinstance(patterns, str) or not isinstance(patterns, Iterable):
        raise PathAllowlistError(f"{field} must be a sequence of pattern strings")
    normalized = set()
    for index, pattern in enumerate(patterns):
        try:
            normalized.add(normalize_pattern(pattern))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"{field}[{index}]: {exc}") from None
    return tuple(sorted(normalized))


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome of checking one path against a :class:`PathPolicy`.

    ``reason`` is ``"allowed"``, ``"denied"`` or ``"not-allowed"``;
    ``pattern`` is the first (in sorted order) pattern that decided it, or
    ``None`` when no allow pattern matched.
    """

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


@dataclass(frozen=True)
class PathPolicy:
    """Allow and deny glob patterns, normalized to sorted unique tuples."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def evaluate(self, path: str) -> PathDecision:
        """Return the :class:`PathDecision` for a single path."""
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
        """Return whether ``path`` is allowed by this policy."""
        return self.evaluate(path).allowed


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate every path, de-duplicated after normalization and sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError(f"policy must be a PathPolicy, got {type(policy).__name__}")
    if isinstance(paths, str) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be a sequence of path strings")
    decisions: dict[str, PathDecision] = {}
    for index, path in enumerate(paths):
        try:
            decision = policy.evaluate(path)
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"paths[{index}]: {exc}") from None
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``policy`` allows."""
    return tuple(decision.path for decision in evaluate_paths(policy, paths) if decision.allowed)
