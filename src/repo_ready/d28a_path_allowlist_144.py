"""Match repository-relative file paths against glob allowlists and denylists.

Paths and patterns are normalized to POSIX form before matching: backslashes
become ``/``, empty and ``.`` segments are dropped, and absolute paths, drive
letters, NUL bytes and ``..`` traversal segments are rejected.

Pattern syntax, applied segment by segment so nothing ever crosses ``/``:

- ``*`` matches any run of characters within one segment, ``?`` exactly one;
- ``[seq]`` and ``[!seq]`` match one character in / not in ``seq``;
- a segment that is exactly ``**`` matches zero or more whole segments.

Matching is case-sensitive. A path is allowed when it matches at least one
allow pattern and no deny pattern; deny always wins, and an empty allowlist
allows nothing. Every function is pure and every result is sorted by path.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

REASON_ALLOWED = "allowed"
REASON_DENIED = "denied"
REASON_NOT_ALLOWED = "not-allowed"

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathAllowlistError(ValueError):
    """Raised for a malformed path, pattern, or argument."""


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path."""
    return _normalize(path, "path")


@dataclass(frozen=True)
class PathDecision:
    """The verdict for one path; ``pattern`` is the rule that decided it."""

    path: str
    allowed: bool
    reason: str
    pattern: str | None = None


@dataclass(frozen=True)
class PathPolicy:
    """Normalized allow and deny glob patterns, in the order given."""

    allow: tuple[str, ...]
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def decide(self, path: str) -> PathDecision:
        """Return the :class:`PathDecision` for a single ``path``."""
        return self._decide_normalized(normalize_path(path))

    def is_allowed(self, path: str) -> bool:
        """Return ``True`` when ``path`` is allowed by this policy."""
        return self.decide(path).allowed

    def _decide_normalized(self, path: str) -> PathDecision:
        segments = tuple(path.split("/"))
        denied_by = _first_match(self.deny, segments)
        if denied_by is not None:
            return PathDecision(path, False, REASON_DENIED, denied_by)
        allowed_by = _first_match(self.allow, segments)
        if allowed_by is not None:
            return PathDecision(path, True, REASON_ALLOWED, allowed_by)
        return PathDecision(path, False, REASON_NOT_ALLOWED)


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Return one decision per distinct normalized path, sorted by path."""
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError(
            f"policy must be a PathPolicy, got {type(policy).__name__}"
        )
    normalized = {
        _normalize(path, f"paths[{index}]")
        for index, path in enumerate(_as_items(paths, "paths"))
    }
    return tuple(policy._decide_normalized(path) for path in sorted(normalized))


def filter_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct normalized allowed paths, sorted."""
    return tuple(
        decision.path
        for decision in evaluate_paths(policy, paths)
        if decision.allowed
    )


def _normalize(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(
            f"{label} must be a string, got {type(value).__name__}"
        )
    if "\x00" in value:
        raise PathAllowlistError(f"{label} must not contain NUL bytes: {value!r}")
    posix = value.replace("\\", "/")
    if not posix.strip():
        raise PathAllowlistError(f"{label} must not be empty")
    if posix.startswith("/") or _DRIVE_RE.match(posix):
        raise PathAllowlistError(f"{label} must be relative, got {value!r}")
    segments = [segment for segment in posix.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise PathAllowlistError(f"{label} must not contain '..' segments: {value!r}")
    if not segments:
        raise PathAllowlistError(f"{label} must name a file, got {value!r}")
    return "/".join(segments)


def _normalize_patterns(patterns: object, label: str) -> tuple[str, ...]:
    normalized = []
    for index, pattern in enumerate(_as_items(patterns, label)):
        item_label = f"{label}[{index}]"
        value = _normalize(pattern, item_label)
        for segment in value.split("/"):
            if "**" in segment and segment != "**":
                raise PathAllowlistError(
                    f"{item_label} may only use '**' as a whole segment: {pattern!r}"
                )
        normalized.append(value)
    return tuple(normalized)


def _as_items(values: object, label: str) -> tuple[object, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PathAllowlistError(
            f"{label} must be an iterable of strings, got {type(values).__name__}"
        )
    return tuple(values)


def _first_match(patterns: tuple[str, ...], segments: tuple[str, ...]) -> str | None:
    for pattern in patterns:
        if _match_segments(tuple(pattern.split("/")), segments):
            return pattern
    return None


def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_match_segments(rest, path[skip:]) for skip in range(len(path) + 1))
    return (
        bool(path)
        and fnmatchcase(path[0], head)
        and _match_segments(rest, path[1:])
    )
