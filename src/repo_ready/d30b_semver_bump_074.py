"""Compute next SemVer 2.0.0 versions from conventional commit titles.

Pure standard library (variant d30b-074).

- ``parse_commit_title`` parses one conventional commit title
  (``type(scope)!: description``) into a frozen ``CommitTitle``.
- ``bump_level`` returns the highest ``BumpLevel`` implied by a sequence of
  titles: a ``!`` marker is breaking (MAJOR); ``feat`` is MINOR; ``fix`` and
  ``perf`` are PATCH; every other type is NONE. Order does not matter.
- ``next_version`` applies that level to a current version and returns a
  ``SemVer``, or ``None`` when no title warrants a release.

Prerelease handling (``prerelease`` is a label such as ``"rc"``):

- Ordinary bump: ``1.2.3`` + minor -> ``1.3.0-rc.1``.
- Same label already pending on the same target: the counter increments,
  ``1.3.0-rc.1`` -> ``1.3.0-rc.2``.
- A current prerelease ``X.Y.Z-pre`` is a pending release of ``X.Y.Z``. A
  bump that the pending core already satisfies keeps that core: for
  ``1.3.0-rc.2`` a fix gives ``1.3.0``, a feat gives ``1.3.0``, a breaking
  change gives ``2.0.0``. A release (``prerelease=None``) drops the prerelease.

Errors: a value of the wrong type raises ``TypeError``. A value of the right
type that is malformed raises ``SemverBumpError`` (a ``ValueError``), of which
``InvalidVersionError`` and ``InvalidCommitTitleError`` are subclasses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from collections.abc import Iterable

__all__ = [
    "BumpLevel",
    "CommitTitle",
    "InvalidCommitTitleError",
    "InvalidVersionError",
    "SemVer",
    "SemverBumpError",
    "bump_level",
    "next_version",
    "parse_commit_title",
]


class SemverBumpError(ValueError):
    """Base class for malformed versions, titles, or labels."""


class InvalidVersionError(SemverBumpError):
    """Raised when a version string or SemVer field is malformed."""


class InvalidCommitTitleError(SemverBumpError):
    """Raised when a commit title is not a conventional commit title."""


class BumpLevel(IntEnum):
    """Release impact of a set of commits, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-((?:{_NUMERIC_ID}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    rf"(?:\.(?:{_NUMERIC_ID}|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
)
_LABEL_RE = re.compile(r"[A-Za-z-][0-9A-Za-z-]*")
_PRE_ID_RE = re.compile(rf"{_NUMERIC_ID}|[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"([A-Za-z]+)"
    r"(?:\(([A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(!)?"
    r": (\S(?:.*\S)?)"
)
_RELEASE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version without build metadata."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if type(value) is not int:
                raise TypeError(f"{field} must be an int, not {type(value).__name__}")
            if value < 0:
                raise InvalidVersionError(f"{field} must be non-negative, got {value}")
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple of str")
        for identifier in self.prerelease:
            if type(identifier) is not str:
                raise TypeError("prerelease identifiers must be str")
            if _PRE_ID_RE.fullmatch(identifier) is None:
                raise InvalidVersionError(f"invalid prerelease identifier: {identifier!r}")

    @classmethod
    def parse(cls, text: str) -> SemVer:
        """Parse ``MAJOR.MINOR.PATCH[-prerelease]`` strictly."""
        if type(text) is not str:
            raise TypeError(f"version must be a str, not {type(text).__name__}")
        match = _SEMVER_RE.fullmatch(text)
        if match is None:
            raise InvalidVersionError(f"not a SemVer 2.0.0 version: {text!r}")
        major, minor, patch, pre = match.groups()
        prerelease = tuple(pre.split(".")) if pre else ()
        return cls(int(major), int(minor), int(patch), prerelease)

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        return f"{core}-{'.'.join(self.prerelease)}" if self.prerelease else core


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    description: str
    breaking: bool

    @property
    def level(self) -> BumpLevel:
        """Release impact of this single commit."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _RELEASE_LEVELS.get(self.type, BumpLevel.NONE)


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
    if type(title) is not str:
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise InvalidCommitTitleError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    return CommitTitle(commit_type.lower(), scope, description, bang is not None)


def _check_titles(titles: object) -> list[CommitTitle]:
    if isinstance(titles, (str, bytes, bytearray)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not a single string")
    parsed: list[CommitTitle] = []
    for title in titles:  # type: ignore[attr-defined]
        parsed.append(parse_commit_title(title))
    return parsed


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest release level implied by ``titles``."""
    return max((commit.level for commit in _check_titles(titles)), default=BumpLevel.NONE)


def _target_core(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    pending = bool(current.prerelease)
    major, minor, patch = current.major, current.minor, current.patch
    if level is BumpLevel.MAJOR:
        if pending and minor == 0 and patch == 0:
            return major, minor, patch
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        if pending and patch == 0:
            return major, minor, patch
        return major, minor + 1, 0
    if pending:
        return major, minor, patch
    return major, minor, patch + 1


def next_version(
    current: str | SemVer,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> SemVer | None:
    """Return the next version for ``titles``, or ``None`` if nothing releases.

    ``prerelease`` is an optional label (for example ``"rc"``). ``None`` means
    a final release. Malformed input raises ``SemverBumpError``.
    """
    if isinstance(current, str):
        base = SemVer.parse(current)
    elif isinstance(current, SemVer):
        base = current
    else:
        raise TypeError(f"current must be a str or SemVer, not {type(current).__name__}")
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise InvalidVersionError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return None
    major, minor, patch = _target_core(base, level)
    if prerelease is None:
        return SemVer(major, minor, patch)

    same_target = (major, minor, patch) == (base.major, base.minor, base.patch)
    counter = 1
    if (
        same_target
        and len(base.prerelease) == 2
        and base.prerelease[0] == prerelease
        and base.prerelease[1].isdigit()
    ):
        counter = int(base.prerelease[1]) + 1
    return SemVer(major, minor, patch, (prerelease, str(counter)))
