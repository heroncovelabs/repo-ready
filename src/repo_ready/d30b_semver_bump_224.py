"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and the
titles of the commits made since it, and returns the version to release:

- A breaking change (``type!:`` or ``type(scope)!:``) bumps MAJOR.
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH.
- Any other type (``docs``, ``chore``, ...) does not trigger a release; when
  no commit triggers one, the current version is returned unchanged.
- Passing ``prerelease="rc"`` produces ``X.Y.Z-rc.N``. Starting from a
  prerelease of the same target release, the counter is incremented
  (``1.3.0-rc.1`` -> ``1.3.0-rc.2``); otherwise it starts at 1.
- Without ``prerelease``, a current prerelease graduates to its release
  (``1.3.0-rc.2`` + ``fix`` -> ``1.3.0``) unless the commits require a
  larger bump than the prerelease already carries.
- Build metadata is never carried over.

Input is validated strictly: versions and titles must match the grammar
exactly (no surrounding whitespace, no trailing newline, no leading zeros),
and a result that would not have higher precedence than the current version
is refused.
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
]

_NUMBER = r"0|[1-9][0-9]*"
_PRE_IDENT = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRE_IDENT})(?:\.(?:{_PRE_IDENT}))*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^\x00-\x20\x7f()]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\x00-\x20\x7f](?:[^\x00-\x1f\x7f]*[^\x00-\x20\x7f])?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release impact of a set of commits, ordered by size."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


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
        for name, pattern in (("prerelease", _PRE_IDENT_RE), ("build", _BUILD_IDENT_RE)):
            idents = getattr(self, name)
            if not isinstance(idents, tuple) or not all(
                isinstance(ident, str) and pattern.fullmatch(ident) for ident in idents
            ):
                raise SemverBumpError(f"invalid {name} identifiers: {idents!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def release(self) -> Version:
        """This version without prerelease or build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        pre = tuple((0, int(ident), "") if ident.isdigit() else (1, 0, ident) for ident in self.prerelease)
        return (self.major, self.minor, self.patch, not self.prerelease, pre)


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
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the largest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
        level = max(level, commit.level)
    return level


def _bump(release: Version, level: BumpLevel) -> Version:
    if level is BumpLevel.MAJOR:
        return Version(release.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(release.major, release.minor + 1, 0)
    return Version(release.major, release.minor, release.patch + 1)


def _carried_level(release: Version) -> BumpLevel:
    """The bump a prerelease of ``release`` already represents."""
    if release.patch:
        return BumpLevel.PATCH
    if release.minor:
        return BumpLevel.MINOR
    return BumpLevel.MAJOR


def next_version(current: Version | str, titles: Iterable[str], prerelease: str | None = None) -> Version:
    """Return the version to release after ``current`` given commit ``titles``."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, got {type(prerelease).__name__}")
        if not _LABEL_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    release = current.release
    if not current.prerelease or level > _carried_level(release):
        release = _bump(release, level)
    if prerelease is None:
        return release

    counter = 1
    if release == current.release and len(current.prerelease) == 2:
        label, number = current.prerelease
        if label == prerelease and number.isdigit():
            counter = int(number) + 1
    result = Version(release.major, release.minor, release.patch, (prerelease, str(counter)))
    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"{result} would not be greater than {current}")
    return result
