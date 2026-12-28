"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  They are
normalized before matching: ``.`` and empty segments are dropped, trailing
slashes are removed, and absolute paths, Windows drive or UNC forms,
backslashes, NUL characters and ``..`` segments are rejected with
:class:`PathAllowlistError`.

Pattern semantics mirror the work-packet guard:

* Patterns are matched one path segment at a time.  ``*``, ``?`` and
  ``[...]`` never cross ``/``.
* A segment that is exactly ``**`` matches zero or more segments.
* A pattern grants its whole subtree: ``src/pkg`` covers ``src/pkg/a.py``.
* A path is allowed when at least one allow pattern matches it and no deny
  pattern matches it.  Deny always wins; an empty allowlist allows nothing.

The module is standard-library only and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "PathAllowlist",
    "PathAllowlistError",
    "PathDecision",
    "evaluate_paths",
    "glob_matches",
    "normalize_path",
    "normalize_pattern",
]

_RECURSIVE = "**"
_GLOB_CHARS = frozenset("*?[")
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


def _split_segments(raw: object, *, kind: str, allow_glob: bool) -> tuple[str, ...]:
    if not isinstance(raw, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(raw).__name__}")
    if not raw.strip():
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if raw != raw.strip():
        raise PathAllowlistError(f"{kind} {raw!r} has leading or trailing whitespace")
    bad = sorted({ch for ch in raw if ch in _FORBIDDEN_CHARS})
    if bad:
        shown = ", ".join(repr(ch) for ch in bad)
        raise PathAllowlistError(f"{kind} {raw!r} contains forbidden character(s): {shown}")
    if raw.startswith("/"):
        raise PathAllowlistError(f"{kind} {raw!r} must be repository-relative, not absolute")
    if len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":":
        raise PathAllowlistError(f"{kind} {raw!r} must not contain a drive letter")
    segments: list[str] = []
    for segment in raw.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"{kind} {raw!r} must not contain '..' traversal")
        if not allow_glob and any(ch in _GLOB_CHARS for ch in segment):
            raise PathAllowlistError(f"{kind} {raw!r} must not contain glob characters")
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"{kind} {raw!r} does not name any path segment")
    return tuple(segments)


def normalize_path(raw: object) -> str:
    """Return the canonical POSIX form of a repository-relative file path."""
    return "/".join(_split_segments(raw, kind="path", allow_glob=False))


def normalize_pattern(raw: object) -> str:
    """Return the canonical POSIX form of a glob pattern (``**`` allowed)."""
    return "/".join(_split_segments(raw, kind="pattern", allow_glob=True))


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def glob_matches(pattern: str, path: str) -> bool:
    """Return True when ``pattern`` grants ``path`` (itself or an ancestor directory)."""
    pattern_segments = _split_segments(pattern, kind="pattern", allow_glob=True)
    path_segments = _split_segments(path, kind="path", allow_glob=False)
    return any(
        _match_segments(pattern_segments, path_segments[:end])
        for end in range(1, len(path_segments) + 1)
    )


def _normalized_patterns(values: object, kind: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise PathAllowlistError(f"{kind} must be a sequence of strings, not a single string")
    try:
        items = tuple(values)  # type: ignore[call-overload]
    except TypeError:
        raise PathAllowlistError(f"{kind} must be a sequence of strings") from None
    normalized = set()
    for item in items:
        try:
            normalized.add(normalize_pattern(item))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"{kind} entry: {exc}") from None
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class PathAllowlist:
    """Allow and deny glob patterns.  Patterns are normalized and sorted at construction."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalized_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalized_patterns(self.deny, "deny"))

    def is_allowed(self, path: str) -> bool:
        """Return True when ``path`` is granted by an allow pattern and not denied."""
        normalized = normalize_path(path)
        if any(glob_matches(pattern, normalized) for pattern in self.deny):
            return False
        return any(glob_matches(pattern, normalized) for pattern in self.allow)


@dataclass(frozen=True, order=True)
class PathDecision:
    """The verdict for one path, with the patterns that produced it."""

    path: str
    allowed: bool
    matched_allow: tuple[str, ...] = ()
    matched_deny: tuple[str, ...] = ()


def evaluate_paths(allowlist: PathAllowlist, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate many paths; returns one decision per distinct path, sorted by path."""
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError("allowlist must be a PathAllowlist")
    if isinstance(paths, str):
        raise PathAllowlistError("paths must be an iterable of strings, not a single string")
    try:
        items = tuple(paths)
    except TypeError:
        raise PathAllowlistError("paths must be an iterable of strings") from None
    decisions = []
    for normalized in sorted({normalize_path(item) for item in items}):
        matched_allow = tuple(p for p in allowlist.allow if glob_matches(p, normalized))
        matched_deny = tuple(p for p in allowlist.deny if glob_matches(p, normalized))
        decisions.append(
            PathDecision(
                path=normalized,
                allowed=bool(matched_allow) and not matched_deny,
                matched_allow=matched_allow,
                matched_deny=matched_deny,
            )
        )
    return tuple(decisions)
