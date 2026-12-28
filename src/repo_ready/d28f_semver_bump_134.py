"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``bump_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns a
``BumpResult``:

- ``feat`` bumps minor, ``fix`` and ``perf`` bump patch and a ``!`` marker
  bumps major; any other type does not trigger a release. While the major
  version is 0, breaking changes bump minor instead (SemVer item 4).
- With ``prerelease="rc"`` the bumped version gets ``-rc.1``; bumping again
  from a pending ``rc`` of the same release increments the counter.
- A pending prerelease is promoted to its release when that release already
  covers the requested bump (``1.3.0-rc.2`` + ``feat`` -> ``1.3.0``).
- Build metadata is ignored for precedence and dropped from bumped versions.
- With no release-triggering commits the version is returned unchanged.

Malformed input raises ``SemverBumpError`` (a ``ValueError``), as does any
bump whose result would not have higher precedence than the current version.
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
    "bump_version",
    "parse_commit_title",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"({_NUMBER})\.({_NUMBER})\.({_NUMBER})"
    rf"(?:-({_PRERELEASE_IDENT}(?:\.{_PRERELEASE_IDENT})*))?"
    rf"(?:\+({_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRERELEASE_IDENT_RE = re.compile(_PRERELEASE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_CHANNEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s]+)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)"
)

_TYPE_LEVELS = {"feat": 2, "fix": 1, "perf": 1}


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or bump requests."""


class BumpLevel(IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; identifiers are stored without separators."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative int")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    @classmethod
    def parse(cls, text: object) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise SemverBumpError("version must be a string")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"{text!r} is not a valid SemVer 2.0.0 version")
        major, minor, patch, prerelease, build = match.groups()
        return cls(
            int(major),
            int(minor),
            int(patch),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def release(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    @property
    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (*self.release, not self.prerelease, prerelease)

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.release)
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

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return BumpLevel(_TYPE_LEVELS.get(self.type, 0))


@dataclass(frozen=True)
class BumpResult:
    current: Version
    next: Version
    level: BumpLevel
    drivers: tuple[str, ...]  # titles that determined ``level``, in input order

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _check_identifiers(field: str, idents: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(idents, tuple) or not all(
        isinstance(ident, str) and pattern.fullmatch(ident) for ident in idents
    ):
        raise SemverBumpError(f"{field} must be a tuple of valid identifiers")


def parse_commit_title(title: object) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is normalised to lowercase."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"{title!r} is not a conventional commit title")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def _bump_release(version: Version, level: BumpLevel) -> Version:
    major, minor, patch = version.release
    if version.prerelease and (
        level == BumpLevel.PATCH
        or (level == BumpLevel.MINOR and patch == 0)
        or (level == BumpLevel.MAJOR and minor == 0 and patch == 0)
    ):
        return Version(major, minor, patch)
    if level == BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level == BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _prerelease_counter(version: Version, base: Version, channel: str) -> int:
    pre = version.prerelease
    if version.release != base.release or not pre or pre[0] != channel:
        return 1
    if len(pre) >= 2 and pre[1].isdigit():
        return int(pre[1]) + 1
    return 1


def bump_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version for ``current`` given the commit ``titles``."""
    version = current if isinstance(current, Version) else Version.parse(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of strings")
    if prerelease is not None and (
        not isinstance(prerelease, str) or not _CHANNEL_RE.fullmatch(prerelease)
    ):
        raise SemverBumpError("prerelease must be a non-numeric identifier")

    commits: list[tuple[str, CommitTitle]] = []
    for index, title in enumerate(titles):
        try:
            commits.append((title, parse_commit_title(title)))
        except SemverBumpError:
            raise SemverBumpError(
                f"titles[{index}] is not a conventional commit title"
            ) from None

    raw_level = max((commit.level for _, commit in commits), default=BumpLevel.NONE)
    if raw_level == BumpLevel.NONE:
        return BumpResult(version, version, BumpLevel.NONE, ())
    drivers = tuple(title for title, commit in commits if commit.level == raw_level)
    level = raw_level
    if version.major == 0 and level == BumpLevel.MAJOR:
        level = BumpLevel.MINOR

    base = _bump_release(version, level)
    if prerelease is None:
        bumped = base
    else:
        counter = _prerelease_counter(version, base, prerelease)
        bumped = Version(*base.release, (prerelease, str(counter)))
    if bumped.precedence_key <= version.precedence_key:
        raise SemverBumpError(f"next version {bumped} would not be greater than {version}")
    return BumpResult(version, bumped, level, drivers)
