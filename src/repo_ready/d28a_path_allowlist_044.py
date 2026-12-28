"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  Before matching,
each path is normalized: backslashes are rejected, ``.`` and empty segments
are dropped, and absolute paths, drive-qualified paths, NUL bytes and any
``..`` segment raise :class:`PathAllowlistError`.  Traversal is therefore never
silently collapsed; it is an error.

Patterns use one glob segment per path segment (``*``, ``?`` and ``[...]``
never cross ``/``); a segment that is exactly ``**`` matches zero or more
path segments.  A deny pattern always wins over an allow pattern.  An empty
allowlist allows nothing.

The module is pure: standard library only, no I/O, no global state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "PathAllowlist",
    "PathDecision",
    "normalize_repo_path",
    "normalize_pattern",
    "match_pattern",
    "evaluate_path",
    "filter_paths",
    "allowlist_from_mapping",
]

_RECURSIVE = "**"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


def _normalize(value: object, *, kind: str, allow_glob: bool) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a str, got {type(value).__name__}")
    if value == "":
        raise PathAllowlistError(f"{kind} must not be empty")
    if "\x00" in value:
        raise PathAllowlistError(f"{kind} must not contain NUL bytes: {value!r}")
    if "\\" in value:
        raise PathAllowlistError(f"{kind} must use '/' separators, not backslashes: {value!r}")
    if value.startswith("/"):
        raise PathAllowlistError(f"{kind} must be repository-relative, not absolute: {value!r}")
    if len(value) >= 2 and value[1] == ":" and value[0].isascii() and value[0].isalpha():
        raise PathAllowlistError(f"{kind} must not be drive-qualified: {value!r}")

    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"{kind} must not contain '..' traversal: {value!r}")
        if not allow_glob and any(ch in segment for ch in "*?["):
            raise PathAllowlistError(f"{kind} must not contain glob characters: {value!r}")
        segments.append(segment)

    if not segments:
        raise PathAllowlistError(f"{kind} does not name any path segment: {value!r}")
    return "/".join(segments)


def normalize_repo_path(path: object) -> str:
    """Return ``path`` in canonical POSIX form, or raise :class:`PathAllowlistError`."""
    return _normalize(path, kind="path", allow_glob=False)


def normalize_pattern(pattern: object) -> str:
    """Return a canonical glob ``pattern``, or raise :class:`PathAllowlistError`."""
    return _normalize(pattern, kind="pattern", allow_glob=True)


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        # Zero segments, or consume one segment and keep the ** open.
        if _match_segments(rest, path):
            return True
        return bool(path) and _match_segments(pattern, path[1:])
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


def match_pattern(pattern: object, path: object) -> bool:
    """Return True when the glob ``pattern`` matches the repository ``path``."""
    pattern_norm = normalize_pattern(pattern)
    path_norm = normalize_repo_path(path)
    return _match_segments(tuple(pattern_norm.split("/")), tuple(path_norm.split("/")))


@dataclass(frozen=True)
class PathAllowlist:
    """Immutable allow and deny glob patterns.  Patterns are normalized on creation."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise PathAllowlistError(f"{field_name} must be a sequence of patterns")
            normalized = tuple(normalize_pattern(item) for item in value)
            object.__setattr__(self, field_name, tuple(sorted(set(normalized))))


@dataclass(frozen=True)
class PathDecision:
    """Outcome of evaluating one path against a :class:`PathAllowlist`."""

    path: str
    allowed: bool
    reason: str
    matched_patterns: tuple[str, ...] = field(default=())


def evaluate_path(path: object, allowlist: PathAllowlist) -> PathDecision:
    """Decide whether ``path`` is permitted by ``allowlist``."""
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError(
            f"allowlist must be a PathAllowlist, got {type(allowlist).__name__}"
        )
    path_norm = normalize_repo_path(path)
    denied = tuple(p for p in allowlist.deny if match_pattern(p, path_norm))
    if denied:
        return PathDecision(path_norm, False, "denied", denied)
    allowed = tuple(p for p in allowlist.allow if match_pattern(p, path_norm))
    if allowed:
        return PathDecision(path_norm, True, "allowed", allowed)
    if not allowlist.allow:
        return PathDecision(path_norm, False, "no allow patterns", ())
    return PathDecision(path_norm, False, "not allowed", ())


def filter_paths(paths: Iterable[object], allowlist: PathAllowlist) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``allowlist`` permits.

    Raises :class:`PathAllowlistError` if any entry is malformed or if
    ``paths`` is a bare string.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be an iterable of path strings, not a single string")
    permitted = {
        decision.path
        for decision in (evaluate_path(p, allowlist) for p in paths)
        if decision.allowed
    }
    return tuple(sorted(permitted))


def allowlist_from_mapping(record: object) -> PathAllowlist:
    """Build a :class:`PathAllowlist` from ``{"allow": [...], "deny": [...]}``.

    Missing keys default to empty.  Unknown keys, non-mapping records and
    non-list values are rejected.
    """
    if not isinstance(record, Mapping):
        raise PathAllowlistError(f"allowlist record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in ("allow", "deny"))
    if unknown:
        raise PathAllowlistError(f"unknown allowlist record keys: {', '.join(unknown)}")
    values: dict[str, tuple[str, ...]] = {}
    for key in ("allow", "deny"):
        raw = record.get(key, [])
        if not isinstance(raw, (list, tuple)):
            raise PathAllowlistError(f"{key} must be a list of patterns, got {type(raw).__name__}")
        values[key] = tuple(raw)
    return PathAllowlist(allow=values["allow"], deny=values["deny"])
