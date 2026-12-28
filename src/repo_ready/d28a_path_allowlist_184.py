"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are normalized to POSIX form before matching: backslashes
become forward slashes, ``.`` and empty segments are dropped, and surrounding
whitespace is stripped.  Absolute paths, drive-qualified paths, NUL bytes and
any ``..`` segment are rejected with :class:`PathAllowlistError`, so a path can
never escape the repository root.

Patterns are matched one segment at a time: ``*``, ``?`` and ``[...]`` never
cross ``/``, and a segment that is exactly ``**`` matches zero or more
segments.  A pattern covers its whole subtree, so ``src/pkg`` also covers
``src/pkg/a.py``.  A path is permitted when some allow pattern covers it and no
deny pattern does; an empty allowlist permits nothing.

The module is pure: it uses only the standard library and has no side effects.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "GlobPattern",
    "PathPolicy",
    "PathDecision",
    "PathReport",
    "normalize_repo_path",
    "compile_pattern",
    "evaluate_paths",
]

_RECURSIVE = "**"
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or policies."""


def _clean_segments(raw: object, label: str) -> tuple[str, ...]:
    if not isinstance(raw, str):
        raise PathAllowlistError(f"{label} must be a string, got {type(raw).__name__}")
    if "\x00" in raw:
        raise PathAllowlistError(f"{label} {raw!r} contains a NUL byte")
    text = raw.strip().replace("\\", "/")
    if not text:
        raise PathAllowlistError(f"{label} must not be empty")
    if text.startswith("/"):
        raise PathAllowlistError(f"{label} {raw!r} must be relative, not absolute")
    if _DRIVE_RE.match(text):
        raise PathAllowlistError(f"{label} {raw!r} must not carry a drive letter")
    segments = tuple(seg for seg in text.split("/") if seg not in ("", "."))
    if ".." in segments:
        raise PathAllowlistError(f"{label} {raw!r} contains a '..' traversal segment")
    if not segments:
        raise PathAllowlistError(f"{label} {raw!r} does not name any path segment")
    return segments


def normalize_repo_path(raw: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`PathAllowlistError` for non-strings, empty or root-only
    values, absolute or drive-qualified paths, NUL bytes, and ``..`` segments.
    """
    return "/".join(_clean_segments(raw, "path"))


def _segment_match(pattern: Sequence[str], path: Sequence[str]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_segment_match(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _segment_match(rest, path[1:])


@dataclass(frozen=True, order=True)
class GlobPattern:
    """A validated, normalized glob pattern such as ``src/**/*.py``."""

    text: str
    segments: tuple[str, ...]

    def covers(self, path: str) -> bool:
        """Return True if this pattern matches ``path`` or one of its ancestors."""
        path_segments = normalize_repo_path(path).split("/")
        return any(
            _segment_match(self.segments, path_segments[:depth])
            for depth in range(1, len(path_segments) + 1)
        )


def compile_pattern(raw: str) -> GlobPattern:
    """Validate and normalize a glob pattern; raises :class:`PathAllowlistError`."""
    segments = _clean_segments(raw, "pattern")
    return GlobPattern(text="/".join(segments), segments=segments)


@dataclass(frozen=True)
class PathPolicy:
    """Allow and deny patterns.  Deny patterns override allow patterns."""

    allow: tuple[GlobPattern, ...] = ()
    deny: tuple[GlobPattern, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise PathAllowlistError(f"{field_name} must be a sequence of patterns")
            items = tuple(value)
            for item in items:
                if not isinstance(item, GlobPattern):
                    raise PathAllowlistError(
                        f"{field_name} entries must be GlobPattern, got {type(item).__name__}"
                    )
            unique = tuple(sorted(set(items)))
            object.__setattr__(self, field_name, unique)

    @classmethod
    def from_strings(cls, allow: Iterable[str] = (), deny: Iterable[str] = ()) -> PathPolicy:
        """Build a policy from raw pattern strings, validating each one."""
        for name, value in (("allow", allow), ("deny", deny)):
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise PathAllowlistError(f"{name} must be an iterable of pattern strings")
        return cls(
            allow=tuple(compile_pattern(p) for p in allow),
            deny=tuple(compile_pattern(p) for p in deny),
        )

    def decide(self, path: str) -> PathDecision:
        """Return the decision for one path."""
        normalized = normalize_repo_path(path)
        denied_by = next((p.text for p in self.deny if p.covers(normalized)), None)
        if denied_by is not None:
            return PathDecision(normalized, False, f"denied by {denied_by!r}")
        allowed_by = next((p.text for p in self.allow if p.covers(normalized)), None)
        if allowed_by is not None:
            return PathDecision(normalized, True, f"allowed by {allowed_by!r}")
        return PathDecision(normalized, False, "no allow pattern matches")


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome for one normalized path."""

    path: str
    allowed: bool
    reason: str


@dataclass(frozen=True)
class PathReport:
    """Decisions for a batch of paths, sorted by path and de-duplicated."""

    decisions: tuple[PathDecision, ...]

    @property
    def allowed(self) -> tuple[str, ...]:
        return tuple(d.path for d in self.decisions if d.allowed)

    @property
    def denied(self) -> tuple[str, ...]:
        return tuple(d.path for d in self.decisions if not d.allowed)


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> PathReport:
    """Evaluate many paths; malformed entries raise :class:`PathAllowlistError`."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError("policy must be a PathPolicy")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be an iterable of strings")
    decisions = {policy.decide(path) for path in paths}
    return PathReport(decisions=tuple(sorted(decisions)))
