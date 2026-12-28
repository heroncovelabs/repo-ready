"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns a
``BumpResult``:

- a ``!`` after the type/scope marks a breaking change and bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- every other type (``docs``, ``chore``, ...) triggers no release, in which
  case the current version is returned unchanged.

The bump level is the highest level of any commit, so the result does not
depend on commit order. Build metadata is dropped from bumped versions.

Prereleases: if the current version is a prerelease whose release target
already covers the requested bump (``1.2.0-rc.1`` + ``fix``), the target is
reused instead of bumped again. Passing ``prerelease="rc"`` yields
``<target>-rc.N``, incrementing ``N`` when the current version is already an
``rc`` prerelease of the same target and starting at ``1`` otherwise.

All invalid input raises ``SemverBumpError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "classify_commit",
    "next_version",
    "parse_commit_title",
]

_NUMERIC = r"0|[1-9][0-9]*"
_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(_IDENTIFIER)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_CHANNEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^\s()]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S.*)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class BumpLevel(IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict SemVer string such as ``1.2.3-rc.1+build.5``."""
        if not isinstance(text, str):
            raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"invalid semantic version: {text!r}")
        prerelease = match.group("prerelease")
        build = match.group("build")
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def release(self) -> Version:
        """This version without prerelease and build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[CommitTitle, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _check_identifiers(name: str, parts: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(parts, tuple):
        raise SemverBumpError(f"{name} must be a tuple of strings")
    for part in parts:
        if not isinstance(part, str) or not pattern.fullmatch(part):
            raise SemverBumpError(f"invalid {name} identifier: {part!r}")


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title.rstrip())
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def classify_commit(commit: CommitTitle) -> BumpLevel:
    """Return the bump level a single commit requires."""
    if commit.breaking:
        return BumpLevel.MAJOR
    if commit.type in _MINOR_TYPES:
        return BumpLevel.MINOR
    if commit.type in _PATCH_TYPES:
        return BumpLevel.PATCH
    return BumpLevel.NONE


def _pending_level(version: Version) -> BumpLevel:
    """Bump level that a prerelease's release target already represents."""
    if version.patch:
        return BumpLevel.PATCH
    if version.minor:
        return BumpLevel.MINOR
    return BumpLevel.MAJOR


def _bump(version: Version, level: BumpLevel) -> Version:
    if version.prerelease and _pending_level(version) >= level:
        return version.release
    if level is BumpLevel.MAJOR:
        return Version(version.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def _with_prerelease(current: Version, target: Version, channel: str) -> Version:
    counter = 1
    pre = current.prerelease
    if current.release == target and len(pre) == 2 and pre[0] == channel and pre[1].isdigit():
        counter = int(pre[1]) + 1
    return Version(target.major, target.minor, target.patch, (channel, str(counter)))


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version after ``current`` given commit ``titles``.

    ``prerelease`` is an optional channel name (``alpha``, ``rc``, ...).
    Malformed titles raise ``SemverBumpError`` naming their position.
    """
    version = current if isinstance(current, Version) else Version.parse(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of strings")
    if prerelease is not None and (
        not isinstance(prerelease, str) or not _CHANNEL_RE.fullmatch(prerelease)
    ):
        raise SemverBumpError(f"invalid prerelease channel: {prerelease!r}")

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None

    level = max((classify_commit(commit) for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        bumped = version
    else:
        bumped = _bump(version, level)
        if prerelease is not None:
            bumped = _with_prerelease(version, bumped, prerelease)
    return BumpResult(current=version, next=bumped, level=level, commits=tuple(commits))
