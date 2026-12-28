"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
permitted only when it matches at least one ``allow`` pattern and no ``deny``
pattern; deny always wins and an empty allowlist permits nothing.

Paths and patterns are normalized to POSIX form before use: backslashes become
``/``, repeated slashes and ``.`` segments are dropped, and a trailing slash is
ignored.  Absolute paths, drive-qualified paths, NUL characters and any ``..``
segment are rejected with :class:`PathAllowlistError` rather than resolved, so
a path can never escape the repository root.

Patterns are matched one segment at a time: ``*``, ``?`` and ``[...]`` never
cross ``/``, and a segment that is exactly ``**`` matches zero or more
segments.  Matching is case-sensitive on every platform.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

ALLOWED = "allowed"
DENIED = "denied"
NOT_ALLOWED = "not-allowed"

_RECURSIVE = "**"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


def _split(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{what} {value!r} contains a NUL character")
    posix = value.replace("\\", "/")
    if posix.startswith("/"):
        raise PathAllowlistError(f"{what} {value!r} must be relative, not absolute")
    if len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha():
        raise PathAllowlistError(f"{what} {value!r} must not include a drive letter")
    segments = tuple(part for part in posix.split("/") if part not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{what} {value!r} must not contain '..' segments")
    if not segments:
        raise PathAllowlistError(f"{what} {value!r} does not name a file")
    return segments


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Raises :class:`PathAllowlistError` for non-strings, empty values, absolute
    or drive-qualified paths, NUL characters and ``..`` traversal.
    """
    return "/".join(_split(path, "path"))


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized with the same rules as :func:`normalize_path`."""
    return "/".join(_split(pattern, "pattern"))


@lru_cache(maxsize=1024)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[index:]) for index in range(len(path) + 1))
    return bool(path) and fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def matches(pattern: str, path: str) -> bool:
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


@dataclass(frozen=True)
class PathDecision:
    """Outcome of checking one path against a :class:`PathPolicy`.

    ``reason`` is :data:`ALLOWED`, :data:`DENIED` or :data:`NOT_ALLOWED`.
    ``pattern`` is the deciding pattern (the first match in sorted order), or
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
        """Return the :class:`PathDecision` for a single ``path``."""
        segments = _split(path, "path")
        normalized = "/".join(segments)
        for pattern in self.deny:
            if _match_segments(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, False, DENIED, pattern)
        for pattern in self.allow:
            if _match_segments(tuple(pattern.split("/")), segments):
                return PathDecision(normalized, True, ALLOWED, pattern)
        return PathDecision(normalized, False, NOT_ALLOWED)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is permitted by this policy."""
        return self.evaluate(path).allowed


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate every path, returning one decision per distinct normalized path.

    Decisions are sorted by normalized path.  A malformed entry raises
    :class:`PathAllowlistError` naming its index.
    """
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError("policy must be a PathPolicy")
    if isinstance(paths, str) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be an iterable of path strings")
    decisions: dict[str, PathDecision] = {}
    for index, path in enumerate(paths):
        try:
            decision = policy.evaluate(path)
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"paths[{index}]: {exc}") from None
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``policy`` permits."""
    return tuple(d.path for d in evaluate_paths(policy, paths) if d.allowed)
