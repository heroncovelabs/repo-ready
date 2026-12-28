"""Match repository-relative POSIX file paths against glob allowlists and denylists.

Paths and patterns are normalized before use: ``\\`` separators and NUL bytes
are rejected, absolute paths and ``..`` segments are rejected, and empty or
``.`` segments are dropped.  Patterns are matched one path segment at a time
with :func:`fnmatch.fnmatchcase` semantics (``*``, ``?`` and ``[...]`` never
cross ``/``).  A segment that is exactly ``**`` matches zero or more segments.
Unlike the disjoint-path guard, a pattern grants only the paths it matches;
``src/pkg`` does not implicitly cover ``src/pkg/a.py``.

Decision rule for :func:`evaluate_path`: a denylist match always wins; otherwise
the path is allowed only if some allowlist pattern matches; an empty allowlist
allows nothing.

The module is pure: it performs no I/O and has no third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "PathDecision",
    "evaluate_path",
    "filter_paths",
    "match_path",
    "normalize_path",
    "normalize_pattern",
]

_RECURSIVE = "**"
_CURRENT = "."
_PARENT = ".."


class PathAllowlistError(ValueError):
    """Raised when a path, pattern, or rule collection is malformed."""


@dataclass(frozen=True, slots=True)
class PathDecision:
    """Outcome of evaluating one path against allow and deny patterns.

    ``matched_allow`` and ``matched_deny`` hold the normalized patterns that
    matched, sorted and de-duplicated.
    """

    path: str
    allowed: bool
    matched_allow: tuple[str, ...]
    matched_deny: tuple[str, ...]

    @property
    def reason(self) -> str:
        if self.matched_deny:
            return "denied: matches denylist pattern " + ", ".join(self.matched_deny)
        if self.matched_allow:
            return "allowed: matches allowlist pattern " + ", ".join(self.matched_allow)
        return "denied: no allowlist pattern matches"


def _split_segments(value: str, kind: str, original: str) -> list[str]:
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} {original!r} contains a NUL byte")
    if "\\" in value:
        raise PathAllowlistError(f"{kind} {original!r} uses backslashes; use POSIX '/' separators")
    if value.startswith("/"):
        raise PathAllowlistError(f"{kind} {original!r} is absolute; expected a repository-relative path")
    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            raise PathAllowlistError(f"{kind} {original!r} contains '..' traversal")
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"{kind} {original!r} is empty after normalization")
    return segments


def _validate_text(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{kind} must not be empty or whitespace-only")
    return value


def normalize_path(path: object) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`PathAllowlistError` for non-strings, empty input, absolute
    paths, backslashes, NUL bytes, and ``..`` traversal.
    """
    text = _validate_text(path, "path")
    return "/".join(_split_segments(text, "path", text))


def normalize_pattern(pattern: object) -> str:
    """Return the canonical form of a glob pattern.

    Applies the same rules as :func:`normalize_path`; glob characters are kept.
    """
    text = _validate_text(pattern, "pattern")
    return "/".join(_split_segments(text, "pattern", text))


def _segments_match(path_segments: Sequence[str], pattern_segments: Sequence[str]) -> bool:
    """Match segment lists, treating a ``**`` segment as zero or more segments.

    Uses a set of reachable path offsets so the cost stays polynomial even with
    several ``**`` segments.
    """
    n = len(path_segments)
    states = {0}
    for pattern_segment in pattern_segments:
        if pattern_segment == _RECURSIVE:
            if not states:
                break
            start = min(states)
            states = set(range(start, n + 1))
        else:
            states = {
                offset + 1
                for offset in states
                if offset < n and fnmatchcase(path_segments[offset], pattern_segment)
            }
            if not states:
                return False
    return n in states


def match_path(path: object, pattern: object) -> bool:
    """Return True when the normalized ``path`` matches the normalized ``pattern``."""
    path_segments = _split_segments(_validate_text(path, "path"), "path", str(path))
    pattern_segments = _split_segments(_validate_text(pattern, "pattern"), "pattern", str(pattern))
    return _segments_match(path_segments, pattern_segments)


def _normalize_patterns(patterns: object, kind: str) -> tuple[str, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Iterable):
        raise PathAllowlistError(f"{kind} must be a sequence of patterns, not {type(patterns).__name__}")
    normalized: set[str] = set()
    for item in patterns:
        if not isinstance(item, str):
            raise PathAllowlistError(f"{kind} entries must be str, got {type(item).__name__}")
        normalized.add(normalize_pattern(item))
    return tuple(sorted(normalized))


def evaluate_path(
    path: object,
    allow: Iterable[object] = (),
    deny: Iterable[object] = (),
) -> PathDecision:
    """Evaluate one path against allow and deny patterns.

    Raises :class:`PathAllowlistError` when the path, a pattern, or the pattern
    collections are malformed.
    """
    normalized_path = normalize_path(path)
    allow_patterns = _normalize_patterns(allow, "allow")
    deny_patterns = _normalize_patterns(deny, "deny")
    path_segments = normalized_path.split("/")
    matched_allow = tuple(
        p for p in allow_patterns if _segments_match(path_segments, p.split("/"))
    )
    matched_deny = tuple(
        p for p in deny_patterns if _segments_match(path_segments, p.split("/"))
    )
    allowed = not matched_deny and bool(matched_allow)
    return PathDecision(
        path=normalized_path,
        allowed=allowed,
        matched_allow=matched_allow,
        matched_deny=matched_deny,
    )


def filter_paths(
    paths: Iterable[object],
    allow: Iterable[object] = (),
    deny: Iterable[object] = (),
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that are allowed.

    All paths are validated, so a malformed entry raises even if it would have
    been denied.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError(f"paths must be a sequence of paths, not {type(paths).__name__}")
    allow_patterns = _normalize_patterns(allow, "allow")
    deny_patterns = _normalize_patterns(deny, "deny")
    allowed: set[str] = set()
    for item in paths:
        decision = evaluate_path(item, allow_patterns, deny_patterns)
        if decision.allowed:
            allowed.add(decision.path)
    return tuple(sorted(allowed))
