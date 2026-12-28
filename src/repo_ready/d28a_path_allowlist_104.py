"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns use POSIX syntax and are interpreted relative to the
repository root.  Inputs are normalized before matching: ``\\`` is rejected,
repeated and ``.`` segments are collapsed, and trailing slashes are dropped.
Absolute paths, drive letters, NUL characters and ``..`` segments are
rejected with :class:`PathAllowlistError` so that traversal outside the
repository can never be matched.

Pattern segments are matched one path segment at a time using
:func:`fnmatch.fnmatchcase` semantics (``*``, ``?`` and ``[...]`` never cross
``/``).  A segment that is exactly ``**`` matches zero or more segments.

The module is pure: it uses only the standard library and has no side
effects.  Results are deterministic and sorted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "PathAllowlist",
    "PathDecision",
    "normalize_repo_path",
    "normalize_pattern",
    "match_pattern",
    "evaluate_paths",
]

_RECURSIVE = "**"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathAllowlistError(ValueError):
    """Raised for malformed patterns, paths, or allowlist records."""


def _split_segments(value: str, kind: str) -> tuple[str, ...]:
    """Validate ``value`` and return its non-empty, non-``.`` POSIX segments."""
    if not isinstance(value, str):
        raise PathAllowlistError(f"{kind} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{kind} must be a non-empty string")
    if value != value.strip():
        raise PathAllowlistError(f"{kind} {value!r} has leading or trailing whitespace")
    bad = sorted(_FORBIDDEN_CHARS.intersection(value))
    if bad:
        shown = ", ".join(repr(ch) for ch in bad)
        raise PathAllowlistError(f"{kind} {value!r} contains forbidden character(s): {shown}")
    if value.startswith("/"):
        raise PathAllowlistError(f"{kind} {value!r} must be repository-relative, not absolute")
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        raise PathAllowlistError(f"{kind} {value!r} must not start with a drive letter")
    segments = []
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"{kind} {value!r} contains a '..' traversal segment")
        segments.append(segment)
    return tuple(segments)


def normalize_repo_path(path: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`PathAllowlistError` for non-strings, empty values, absolute
    paths, traversal (``..``), backslashes, NUL characters, or a path that
    normalizes to the repository root.
    """
    segments = _split_segments(path, "path")
    if not segments:
        raise PathAllowlistError(f"path {path!r} does not name a file inside the repository")
    return "/".join(segments)


def normalize_pattern(pattern: str) -> str:
    """Return the canonical POSIX form of a glob allowlist/denylist pattern.

    A pattern that normalizes to the repository root (``"."`` or ``"./"``)
    becomes ``"**"``, which matches every path.  Otherwise the same rules as
    :func:`normalize_repo_path` apply.
    """
    segments = _split_segments(pattern, "pattern")
    if not segments:
        return _RECURSIVE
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


def match_pattern(pattern: str, path: str) -> bool:
    """Return True if the glob ``pattern`` matches the whole ``path``.

    Both arguments are normalized first, so malformed values raise
    :class:`PathAllowlistError`.
    """
    pattern_segments = tuple(normalize_pattern(pattern).split("/"))
    path_segments = tuple(normalize_repo_path(path).split("/"))
    return _match_segments(pattern_segments, path_segments)


@dataclass(frozen=True)
class PathAllowlist:
    """An allowlist of glob patterns with an optional denylist.

    A path is allowed when it matches at least one ``allow`` pattern and no
    ``deny`` pattern.  Patterns are normalized, de-duplicated and sorted at
    construction time.  An empty ``allow`` tuple allows nothing.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise PathAllowlistError(f"{field_name} must be a tuple of pattern strings")
            normalized = tuple(sorted({normalize_pattern(item) for item in value}))
            object.__setattr__(self, field_name, normalized)

    def decide(self, path: str) -> PathDecision:
        """Return the decision for one repository-relative path."""
        normalized = normalize_repo_path(path)
        denied = [p for p in self.deny if match_pattern(p, normalized)]
        if denied:
            return PathDecision(normalized, False, f"denied by {denied[0]}")
        allowed = [p for p in self.allow if match_pattern(p, normalized)]
        if allowed:
            return PathDecision(normalized, True, f"allowed by {allowed[0]}")
        return PathDecision(normalized, False, "not matched by any allow pattern")

    def is_allowed(self, path: str) -> bool:
        """Return True if ``path`` is allowed by this allowlist."""
        return self.decide(path).allowed


@dataclass(frozen=True)
class PathDecision:
    """The outcome of checking one normalized path against an allowlist."""

    path: str
    allowed: bool
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, bool):
            raise PathAllowlistError("allowed must be a bool")
        if not isinstance(self.reason, str) or not self.reason:
            raise PathAllowlistError("reason must be a non-empty string")
        if normalize_repo_path(self.path) != self.path:
            raise PathAllowlistError(f"path {self.path!r} is not normalized")


def evaluate_paths(allowlist: PathAllowlist, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Decide every path in ``paths``; return unique decisions sorted by path.

    Duplicate paths (after normalization) yield one decision.  Malformed
    paths raise :class:`PathAllowlistError` and nothing is returned.
    """
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError("allowlist must be a PathAllowlist")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise PathAllowlistError("paths must be an iterable of strings")
    decisions = {}
    for raw in paths:
        decision = allowlist.decide(raw)
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))
