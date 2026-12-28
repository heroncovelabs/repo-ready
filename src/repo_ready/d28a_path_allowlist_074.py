"""Match repository-relative POSIX paths against glob allowlists and denylists.

Patterns and paths use POSIX separators and are relative to the repository
root.  Paths are normalized before matching (``./`` segments, repeated and
trailing slashes are removed); absolute paths, drive letters, backslashes,
NUL bytes and ``..`` segments are rejected with :class:`PathAllowlistError`.

Glob patterns are matched one segment at a time: ``*``, ``?`` and ``[...]``
never cross ``/``.  A segment that is exactly ``**`` matches zero or more
path segments.  A pattern matches a path only when every segment matches.

The module is pure: it uses only the standard library and has no side
effects (no file system access, no global state).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "PathAllowlistError",
    "PathRule",
    "PathAllowlist",
    "PathDecision",
    "normalize_repo_path",
    "compile_rule",
    "evaluate_paths",
    "filter_allowed_paths",
]

_RECURSIVE = "**"
_CURRENT = "."
_PARENT = ".."


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns, or allowlist records."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise PathAllowlistError(f"{what} must be a non-empty string")
    if "\x00" in value:
        raise PathAllowlistError(f"{what} must not contain NUL bytes: {value!r}")
    if "\\" in value:
        raise PathAllowlistError(f"{what} must use POSIX '/' separators: {value!r}")
    if value.startswith("/"):
        raise PathAllowlistError(f"{what} must be relative, not absolute: {value!r}")
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        raise PathAllowlistError(f"{what} must not start with a drive letter: {value!r}")
    return value


def _segments(value: str, what: str) -> tuple[str, ...]:
    """Split on '/', drop empty and '.' segments, reject '..'."""
    parts: list[str] = []
    for segment in value.split("/"):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            raise PathAllowlistError(f"{what} must not contain '..' segments: {value!r}")
        parts.append(segment)
    return tuple(parts)


def normalize_repo_path(path: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`PathAllowlistError` for non-strings, empty values,
    absolute paths, traversal (``..``), backslashes and paths that reduce to
    the repository root.
    """
    text = _check_text(path, "path")
    parts = _segments(text, "path")
    if not parts:
        raise PathAllowlistError(f"path must name a file below the repository root: {path!r}")
    return "/".join(parts)


def _normalize_pattern(pattern: str) -> tuple[str, ...]:
    text = _check_text(pattern, "pattern")
    parts = _segments(text, "pattern")
    if not parts:
        raise PathAllowlistError(f"pattern must not be empty: {pattern!r}")
    return parts


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        # Zero or more path segments.
        return any(_match_segments(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(rest, path[1:])


@dataclass(frozen=True)
class PathRule:
    """A single validated, normalized glob pattern."""

    pattern: str
    _segments: tuple[str, ...]

    def matches(self, path: str) -> bool:
        """Return True when the normalized form of ``path`` matches this rule."""
        return _match_segments(self._segments, tuple(normalize_repo_path(path).split("/")))


def compile_rule(pattern: str) -> PathRule:
    """Validate ``pattern`` and return a :class:`PathRule`."""
    parts = _normalize_pattern(pattern)
    return PathRule(pattern="/".join(parts), _segments=parts)


def _compile_all(patterns: Iterable[str], what: str) -> tuple[PathRule, ...]:
    if isinstance(patterns, str):
        raise PathAllowlistError(f"{what} must be a sequence of strings, not a single string")
    try:
        items = tuple(patterns)
    except TypeError:
        raise PathAllowlistError(f"{what} must be a sequence of strings") from None
    rules: dict[str, PathRule] = {}
    for item in items:
        try:
            rule = compile_rule(item)
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"invalid {what} entry: {exc}") from None
        rules.setdefault(rule.pattern, rule)
    return tuple(rules[key] for key in sorted(rules))


@dataclass(frozen=True)
class PathAllowlist:
    """Allow patterns and deny patterns.

    A path is allowed when it matches at least one allow pattern and no deny
    pattern.  An empty allow list allows nothing.  Patterns are validated and
    stored sorted and de-duplicated, so equal inputs give equal objects.
    """

    allow: tuple[PathRule, ...]
    deny: tuple[PathRule, ...] = ()

    @classmethod
    def from_patterns(
        cls, allow: Iterable[str] = (), deny: Iterable[str] = ()
    ) -> PathAllowlist:
        return cls(allow=_compile_all(allow, "allow"), deny=_compile_all(deny, "deny"))

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or not all(
                isinstance(rule, PathRule) for rule in value
            ):
                raise PathAllowlistError(f"{field_name} must be a tuple of PathRule objects")

    def decide(self, path: str) -> PathDecision:
        """Return the :class:`PathDecision` for ``path``."""
        normalized = normalize_repo_path(path)
        if any(rule.matches(normalized) for rule in self.deny):
            return PathDecision(normalized, False, "denied")
        if any(rule.matches(normalized) for rule in self.allow):
            return PathDecision(normalized, True, "allowed")
        return PathDecision(normalized, False, "not allowlisted")

    def is_allowed(self, path: str) -> bool:
        return self.decide(path).allowed


@dataclass(frozen=True, order=True)
class PathDecision:
    """The outcome for one normalized path: ``reason`` explains ``allowed``."""

    path: str
    allowed: bool
    reason: str


def evaluate_paths(paths: Iterable[str], allowlist: PathAllowlist) -> tuple[PathDecision, ...]:
    """Decide every path; results are de-duplicated and sorted by path."""
    if not isinstance(allowlist, PathAllowlist):
        raise PathAllowlistError("allowlist must be a PathAllowlist")
    if isinstance(paths, str):
        raise PathAllowlistError("paths must be an iterable of strings, not a single string")
    try:
        items = tuple(paths)
    except TypeError:
        raise PathAllowlistError("paths must be an iterable of strings") from None
    decisions: dict[str, PathDecision] = {}
    for item in items:
        decision = allowlist.decide(item)
        decisions.setdefault(decision.path, decision)
    return tuple(decisions[key] for key in sorted(decisions))


def filter_allowed_paths(paths: Iterable[str], allowlist: PathAllowlist) -> tuple[str, ...]:
    """Return the normalized, sorted, de-duplicated paths that are allowed."""
    return tuple(d.path for d in evaluate_paths(paths, allowlist) if d.allowed)
