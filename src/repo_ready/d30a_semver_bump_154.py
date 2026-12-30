"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns the
next version:

- a ``!`` after the type/scope marks a breaking change and bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- every other type (``docs``, ``chore``, ...) does not trigger a release.

When the current version is a prerelease whose release already covers the
required bump (``1.0.0-rc.1`` plus a ``feat``), the prerelease suffix is
dropped instead of bumping again. Passing ``prerelease="rc"`` produces
``X.Y.Z-rc.N`` and increments ``N`` when continuing the same prerelease line.
Build metadata is never carried over. Every malformed value raises
``SemverBumpError`` (a ``ValueError``).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"

_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_DESCRIPTION_EDGE = r"[^\s\x00-\x1f\x7f]"
_COMMIT_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9_./-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_DESCRIPTION_EDGE}(?:[^\x00-\x1f\x7f]*{_DESCRIPTION_EDGE})?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is invalid."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field, value in (("major", self.major), ("minor", self.minor), ("patch", self.patch)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{field} must be a non-negative integer")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata is ignored)."""
        # A release sorts after all of its prereleases; numeric identifiers
        # sort before alphanumeric ones and compare numerically.
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


def _check_identifiers(field: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise SemverBumpError(f"{field} must be a tuple of identifiers")
    for identifier in identifiers:
        if not isinstance(identifier, str) or pattern.fullmatch(identifier) is None:
            raise SemverBumpError(f"invalid {field} identifier: {identifier!r}")


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    prerelease = match["prerelease"]
    build = match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a single-line ``type(scope)!: description`` commit title."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"invalid conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match["type"],
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump level required by ``titles``."""
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None
        level = max(level, commit.level)
    return level


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort by SemVer precedence; equal-precedence versions are ordered by text."""
    items = list(versions)
    for item in items:
        if not isinstance(item, Version):
            raise SemverBumpError("sort_versions expects Version instances")
    return sorted(items, key=lambda version: (version.precedence_key(), str(version)))


def _release_target(version: Version, level: BumpLevel) -> Version:
    major, minor, patch = version.major, version.minor, version.patch
    if version.prerelease and (
        level is BumpLevel.PATCH
        or (level is BumpLevel.MINOR and patch == 0)
        or (minor == 0 and patch == 0)
    ):
        return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def next_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that should follow ``current`` given ``titles``.

    Without release-worthy commits ``current`` is returned unchanged.
    """
    version = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return version
    target = _release_target(version, level)
    if prerelease is None:
        return target

    counter = 1
    same_line = (version.major, version.minor, version.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    if same_line and len(version.prerelease) == 2 and version.prerelease[0] == prerelease:
        previous = version.prerelease[1]
        if previous.isdigit():
            counter = int(previous) + 1
    candidate = Version(target.major, target.minor, target.patch, (prerelease, str(counter)))
    if candidate.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"prerelease {candidate} would not advance past {version}")
    return candidate
