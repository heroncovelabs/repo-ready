"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  Normalization
collapses ``//`` and ``.`` segments and strips trailing slashes.  Absolute
paths, drive letters, backslashes, NUL bytes and ``..`` segments are rejected
rather than resolved, so a traversal attempt can never be mistaken for an
in-repo path.

A pattern is matched one path segment at a time: ``*``, ``?`` and ``[...]``
never cross ``/``, and a segment that is exactly ``**`` matches zero or more
segments.  A pattern grants its whole subtree, so ``src/*`` covers
``src/pkg/mod.py``.  A path is allowed when it is covered by at least one
allow pattern and by no deny pattern.  Deny patterns always win.

The module is pure: it uses only the standard library and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "PathAllowlist",
    "PathDecision",
    "allowlist_from_mapping",
    "evaluate_paths",
    "normalize_path",
    "normalize_pattern",
    "pattern_matches",
]

_RECURSIVE = "**"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{what} must not be empty")
    for char in _FORBIDDEN_CHARS:
        if char in value:
            name = "NUL byte" if char == "\x00" else "backslash"
            raise PathAllowlistError(f"{what} {value!r} contains a {name}; use POSIX '/' separators")
    return value


def _split(value: str, what: str, *, allow_glob: bool) -> tuple[str, ...]:
    if value.startswith("/"):
        raise PathAllowlistError(f"{what} {value!r} must be repository-relative, not absolute")
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        raise PathAllowlistError(f"{what} {value!r} must not start with a drive letter")
    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"{what} {value!r} contains a '..' traversal segment")
        if not allow_glob and any(char in segment for char in "*?[]"):
            raise PathAllowlistError(f"{what} {value!r} must not contain glob characters")
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"{what} {value!r} does not name any path segment")
    return tuple(segments)


def normalize_path(path: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path."""
    text = _check_text(path, "path")
    return "/".join(_split(text, "path", allow_glob=False))


def normalize_pattern(pattern: str) -> str:
    """Return the canonical POSIX form of a glob pattern (may contain ``*?[]``, ``**``)."""
    text = _check_text(pattern, "pattern")
    segments = _split(text, "pattern", allow_glob=True)
    for segment in segments:
        if segment == _RECURSIVE:
            continue
        if _RECURSIVE in segment:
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
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def pattern_matches(path: str, pattern: str) -> bool:
    """Return True if ``pattern`` covers ``path`` or one of its ancestor directories."""
    normalized_path = normalize_path(path)
    normalized_pattern = normalize_pattern(pattern)
    path_segments = tuple(normalized_path.split("/"))
    pattern_segments = tuple(normalized_pattern.split("/"))
    return any(
        _match_segments(pattern_segments, path_segments[:depth])
        for depth in range(1, len(path_segments) + 1)
    )


def _normalize_patterns(patterns: Iterable[str], what: str) -> tuple[str, ...]:
    if isinstance(patterns, str):
        raise PathAllowlistError(f"{what} must be a sequence of strings, not a single string")
    try:
        items = tuple(patterns)
    except TypeError:
        raise PathAllowlistError(f"{what} must be a sequence of strings") from None
    normalized: set[str] = set()
    for item in items:
        try:
            normalized.add(normalize_pattern(item))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"{what}: {exc}") from None
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class PathAllowlist:
    """An immutable allow/deny rule set.

    ``allow`` and ``deny`` are normalized to sorted, de-duplicated patterns.
    With no allow patterns nothing is allowed.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def is_allowed(self, path: str) -> bool:
        """Return True if ``path`` is covered by an allow pattern and no deny pattern."""
        normalized = normalize_path(path)
        if any(pattern_matches(normalized, pattern) for pattern in self.deny):
            return False
        return any(pattern_matches(normalized, pattern) for pattern in self.allow)


@dataclass(frozen=True, order=True)
class PathDecision:
    """The verdict for one path; ``reason`` is ``allow``, ``deny`` or ``unlisted``."""

    path: str
    allowed: bool
    reason: str


def evaluate_paths(allowlist: PathAllowlist, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Decide every path, returning one decision per distinct normalized path, sorted by path."""
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError("allowlist must be a PathAllowlist instance")
    if isinstance(paths, str):
        raise PathAllowlistError("paths must be an iterable of strings, not a single string")
    try:
        items = tuple(paths)
    except TypeError:
        raise PathAllowlistError("paths must be an iterable of strings") from None
    normalized = sorted({normalize_path(item) for item in items})
    decisions: list[PathDecision] = []
    for path in normalized:
        if any(pattern_matches(path, pattern) for pattern in allowlist.deny):
            decisions.append(PathDecision(path, False, "deny"))
        elif any(pattern_matches(path, pattern) for pattern in allowlist.allow):
            decisions.append(PathDecision(path, True, "allow"))
        else:
            decisions.append(PathDecision(path, False, "unlisted"))
    return tuple(decisions)


def allowlist_from_mapping(record: object) -> PathAllowlist:
    """Build a :class:`PathAllowlist` from ``{"allow": [...], "deny": [...]}``.

    ``deny`` is optional.  Unknown keys and non-mapping records are rejected.
    """
    if not isinstance(record, Mapping):
        raise PathAllowlistError(f"allowlist record must be a mapping, got {type(record).__name__}")
    unknown = set(record) - {"allow", "deny"}
    if unknown:
        raise PathAllowlistError(f"allowlist record has unknown keys: {sorted(map(str, unknown))}")
    if "allow" not in record:
        raise PathAllowlistError("allowlist record must define 'allow'")
    return PathAllowlist(allow=record["allow"], deny=record.get("deny", ()))
