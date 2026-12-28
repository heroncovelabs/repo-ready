"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
permitted when it matches at least one ``allow`` pattern and no ``deny``
pattern; a deny match always wins.  An empty ``allow`` list permits nothing.

Paths and patterns are normalized to POSIX form before use: backslashes become
``/``, empty and ``.`` segments are dropped.  Absolute paths, drive letters,
``..`` segments and NUL characters are rejected with
:class:`PathAllowlistError`, so a path can never escape the repository root.

Patterns are matched one segment at a time with :func:`fnmatch.fnmatchcase`
(``*``, ``?`` and ``[...]`` never cross ``/``); a segment that is exactly
``**`` matches zero or more whole segments.  Matching is case-sensitive.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

_RECURSIVE = "**"

REASON_ALLOWED = "allowed"
REASON_DENIED = "denied"
REASON_NOT_ALLOWED = "not-allowed"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


def _split(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{label} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{label} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{label} {value!r} contains a NUL character")
    posix = value.replace("\\", "/")
    if posix.startswith("/"):
        raise PathAllowlistError(f"{label} {value!r} must be relative, not absolute")
    if len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha():
        raise PathAllowlistError(f"{label} {value!r} must not include a drive letter")
    segments = tuple(part for part in posix.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{label} {value!r} must not contain '..' segments")
    if not segments:
        raise PathAllowlistError(f"{label} {value!r} does not name a file")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path."""
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized; ``**`` must be a whole segment."""
    segments = _split(pattern, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathAllowlistError(
                f"pattern {pattern!r}: '**' must be a whole path segment"
            )
    return "/".join(segments)


def _normalize_patterns(patterns: object, label: str) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)):
        raise PathAllowlistError(f"{label} must be a sequence of strings, not a single string")
    try:
        items = tuple(patterns)  # type: ignore[call-overload]
    except TypeError:
        raise PathAllowlistError(f"{label} must be a sequence of strings") from None
    return tuple(sorted({normalize_pattern(item) for item in items}))


def _segments_match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def match(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            return match(i + 1, j) or (j < len(path) and match(i, j + 1))
        return j < len(path) and fnmatchcase(path[j], pattern[i]) and match(i + 1, j + 1)

    return match(0, 0)


def matches(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern`` after normalization."""
    return _segments_match(
        tuple(normalize_pattern(pattern).split("/")),
        tuple(normalize_path(path).split("/")),
    )


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome of checking one path against a :class:`PathPolicy`.

    ``pattern`` is the first (sorted) pattern responsible for the decision:
    the deny pattern for ``"denied"``, the allow pattern for ``"allowed"``,
    and ``None`` for ``"not-allowed"``.
    """

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


@dataclass(frozen=True)
class PathPolicy:
    """Glob allowlist and denylist; patterns are stored sorted and de-duplicated."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def evaluate(self, path: str) -> PathDecision:
        """Decide whether ``path`` is permitted; deny patterns take precedence."""
        normalized = normalize_path(path)
        segments = tuple(normalized.split("/"))
        for pattern in self.deny:
            if _segments_match(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, False, REASON_DENIED, pattern)
        for pattern in self.allow:
            if _segments_match(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, True, REASON_ALLOWED, pattern)
        return PathDecision(normalized, False, REASON_NOT_ALLOWED)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is permitted by this policy."""
        return self.evaluate(path).allowed


def _paths(paths: object) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)):
        raise PathAllowlistError("paths must be a sequence of strings, not a single string")
    try:
        return tuple(paths)  # type: ignore[call-overload]
    except TypeError:
        raise PathAllowlistError("paths must be a sequence of strings") from None


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate every path, returning one decision per normalized path, sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError("policy must be a PathPolicy")
    unique = {normalize_path(path) for path in _paths(paths)}
    return tuple(policy.evaluate(path) for path in sorted(unique))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths the policy permits."""
    return tuple(d.path for d in evaluate_paths(policy, paths) if d.allowed)
