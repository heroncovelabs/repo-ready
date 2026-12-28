"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are POSIX, repository-relative strings.  Normalization
collapses duplicate slashes and ``.`` segments, strips trailing slashes, and
rejects anything that could escape the repository (absolute paths, ``..``
segments, backslashes, NUL bytes).

Pattern syntax is matched one path segment at a time: ``*``, ``?`` and
``[...]`` never cross ``/``, and a segment that is exactly ``**`` matches zero
or more segments.  A path is allowed when at least one allow pattern matches
it and no deny pattern matches it; deny always wins.

The module is pure: it has no I/O, no global state and no third-party
dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "PathAllowlistError",
    "PathDecision",
    "PathAllowlist",
    "normalize_repo_path",
    "normalize_pattern",
    "match_pattern",
    "evaluate_paths",
    "filter_allowed",
]

_RECURSIVE = "**"
_FORBIDDEN_CHARS = frozenset({"\\", "\x00"})


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


@dataclass(frozen=True, slots=True)
class PathDecision:
    """The verdict for a single normalized repository path."""

    path: str
    allowed: bool
    matched_allow: str | None
    matched_deny: str | None


@dataclass(frozen=True, slots=True)
class PathAllowlist:
    """An immutable set of allow and deny glob patterns.

    Patterns are normalized and de-duplicated on construction, and stored in
    sorted order so that every result derived from them is deterministic.
    """

    allow: tuple[str, ...]
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny"):
            value = getattr(self, field_name)
            if not isinstance(value, (tuple, list)):
                raise PathAllowlistError(
                    f"{field_name} must be a tuple of patterns, got {type(value).__name__}"
                )
        allow = _normalize_patterns(self.allow, "allow")
        deny = _normalize_patterns(self.deny, "deny")
        if not allow:
            raise PathAllowlistError("allow must contain at least one pattern")
        object.__setattr__(self, "allow", allow)
        object.__setattr__(self, "deny", deny)

    def evaluate(self, path: str) -> PathDecision:
        """Return the decision for one path."""
        normalized = normalize_repo_path(path)
        matched_deny = _first_match(self.deny, normalized)
        matched_allow = _first_match(self.allow, normalized)
        allowed = matched_allow is not None and matched_deny is None
        return PathDecision(
            path=normalized,
            allowed=allowed,
            matched_allow=matched_allow,
            matched_deny=matched_deny,
        )

    def is_allowed(self, path: str) -> bool:
        """Return True when *path* is allowed by this allowlist."""
        return self.evaluate(path).allowed


def normalize_repo_path(raw: object) -> str:
    """Normalize a repository-relative file path to canonical POSIX form.

    Raises :class:`PathAllowlistError` for non-strings, empty input, absolute
    paths, ``..`` segments, backslashes, NUL bytes, or paths that reduce to
    the repository root.
    """
    return _normalize(raw, "path", allow_glob=False)


def normalize_pattern(raw: object) -> str:
    """Normalize a glob pattern using the same rules as :func:`normalize_repo_path`.

    Glob characters are permitted; ``**`` is allowed only as a whole segment.
    """
    return _normalize(raw, "pattern", allow_glob=True)


def match_pattern(pattern: object, path: object) -> bool:
    """Return True when the normalized *pattern* matches the normalized *path*."""
    return _match_segments(
        _split(normalize_pattern(pattern)), _split(normalize_repo_path(path))
    )


def evaluate_paths(allowlist: PathAllowlist, paths: Iterable[object]) -> tuple[PathDecision, ...]:
    """Evaluate many paths, returning decisions sorted by normalized path.

    Duplicate paths (after normalization) are reported once.  Any malformed
    entry raises :class:`PathAllowlistError` naming its position.
    """
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError(
            f"allowlist must be a PathAllowlist, got {type(allowlist).__name__}"
        )
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be an iterable of strings, not a single string")
    decisions: dict[str, PathDecision] = {}
    for index, raw in enumerate(paths):
        try:
            decision = allowlist.evaluate(raw)  # type: ignore[arg-type]
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"invalid path at index {index}: {exc}") from None
        decisions.setdefault(decision.path, decision)
    return tuple(decisions[key] for key in sorted(decisions))


def filter_allowed(allowlist: PathAllowlist, paths: Iterable[object]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that are allowed."""
    return tuple(d.path for d in evaluate_paths(allowlist, paths) if d.allowed)


# --- internals -----------------------------------------------------------


def _normalize(raw: object, label: str, *, allow_glob: bool) -> str:
    if not isinstance(raw, str):
        raise PathAllowlistError(f"{label} must be a string, got {type(raw).__name__}")
    if raw == "":
        raise PathAllowlistError(f"{label} must not be empty")
    bad = sorted({c for c in raw if c in _FORBIDDEN_CHARS})
    if bad:
        shown = ", ".join(repr(c) for c in bad)
        raise PathAllowlistError(f"{label} {raw!r} contains forbidden character(s): {shown}")
    if raw.startswith("/"):
        raise PathAllowlistError(f"{label} {raw!r} must be relative, not absolute")
    segments: list[str] = []
    for segment in raw.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"{label} {raw!r} must not contain '..' segments")
        if not allow_glob and any(c in segment for c in "*?["):
            raise PathAllowlistError(
                f"{label} {raw!r} contains glob characters; use a pattern instead"
            )
        if allow_glob and _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathAllowlistError(
                f"{label} {raw!r}: '**' must be an entire segment, got {segment!r}"
            )
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"{label} {raw!r} does not name a repository path")
    return "/".join(segments)


def _normalize_patterns(values: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise PathAllowlistError(f"{field_name} must be a tuple of patterns")
    normalized: set[str] = set()
    for index, raw in enumerate(values):
        try:
            normalized.add(normalize_pattern(raw))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"invalid {field_name} pattern at index {index}: {exc}") from None
    return tuple(sorted(normalized))


def _first_match(patterns: tuple[str, ...], path: str) -> str | None:
    path_segments = _split(path)
    for pattern in patterns:
        if _match_segments(_split(pattern), path_segments):
            return pattern
    return None


def _split(normalized: str) -> tuple[str, ...]:
    return tuple(normalized.split("/"))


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
