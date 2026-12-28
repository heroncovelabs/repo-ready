"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``bump_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns a
``BumpResult`` with the next version:

- a ``!`` after the type/scope marks a breaking change -> major bump;
- ``feat`` -> minor bump; ``fix`` and ``perf`` -> patch bump;
- any other type (``docs``, ``chore``, ...) does not trigger a release.

The highest level across all commits wins, and the result does not depend
on the order of the titles. Build metadata is dropped from bumped versions.

Prereleases follow the npm convention. A prerelease such as
``1.2.0-rc.1`` already reserves ``1.2.0``, so a minor or patch bump releases
``1.2.0`` rather than ``1.3.0``. When ``prerelease="rc"`` is given the result
is ``<target>-rc.N``: ``N`` continues the counter when the current version is
already an ``rc`` prerelease of the same target, and starts at 1 otherwise.
A result that would not have higher precedence than the current version is
rejected.

Invalid input raises ``TypeError`` for wrong types and ``SemverBumpError``
(a ``ValueError``) for malformed values. With ``strict=False`` titles that
are not conventional commits are collected in ``BumpResult.ignored``
instead of raising.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_version",
    "classify_commit",
    "compare_versions",
    "parse_commit_title",
    "parse_version",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_CHANNEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s](?:[^()\r\n]*[^()\s])?)\))?"
    r"(?P<breaking>!)?: (?P<description>\S(?:[^\r\n]*\S)?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease channels."""


class BumpLevel(enum.IntEnum):
    """Release level implied by a commit, ordered from lowest to highest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _check_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be non-negative, got {value}")


def _check_identifiers(name: str, value: object, *, numeric_rule: bool) -> None:
    if not isinstance(value, tuple) or not all(isinstance(part, str) for part in value):
        raise TypeError(f"{name} must be a tuple of str")
    for part in value:
        if not _IDENTIFIER_RE.fullmatch(part):
            raise SemverBumpError(f"invalid {name} identifier: {part!r}")
        if numeric_rule and part.isdigit() and part != "0" and part.startswith("0"):
            raise SemverBumpError(f"numeric {name} identifier has a leading zero: {part!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Use ``precedence_key`` to sort versions."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, numeric_rule=True)
        _check_identifiers("build", self.build, numeric_rule=False)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``bump_version``."""

    previous: Version
    version: Version
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]
    ignored: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.version != self.previous


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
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


def compare_versions(left: Version, right: Version) -> int:
    """Return -1, 0 or 1 comparing SemVer precedence of two versions."""
    if not isinstance(left, Version) or not isinstance(right, Version):
        raise TypeError("compare_versions expects two Version instances")
    a, b = left.precedence_key(), right.precedence_key()
    return (a > b) - (a < b)


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def classify_commit(commit: ConventionalCommit) -> BumpLevel:
    """Return the release level a single commit requires."""
    if not isinstance(commit, ConventionalCommit):
        raise TypeError("classify_commit expects a ConventionalCommit")
    if commit.breaking:
        return BumpLevel.MAJOR
    return _TYPE_LEVELS.get(commit.type, BumpLevel.NONE)


def _release_target(current: Version, level: BumpLevel) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    if current.prerelease:
        # The prerelease already reserves its release if that release is at
        # least as significant as the requested bump.
        if (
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


def _with_prerelease(current: Version, target: Version, channel: str) -> Version:
    counter = 1
    same_base = (current.major, current.minor, current.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    if (
        same_base
        and len(current.prerelease) == 2
        and current.prerelease[0] == channel
        and current.prerelease[1].isdigit()
    ):
        counter = int(current.prerelease[1]) + 1
    return Version(target.major, target.minor, target.patch, (channel, str(counter)))


def bump_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional commit titles.

    Without releasable commits the current version is returned unchanged.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a str or Version, got {type(current).__name__}")
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not a single string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a str, got {type(prerelease).__name__}")
        if not _CHANNEL_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease channel: {prerelease!r}")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    commits: list[ConventionalCommit] = []
    ignored: list[str] = []
    for title in titles:
        if not isinstance(title, str):
            raise TypeError(f"commit title must be a str, got {type(title).__name__}")
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError:
            if strict:
                raise
            ignored.append(title)

    level = max((classify_commit(commit) for commit in commits), default=BumpLevel.NONE)
    if level == BumpLevel.NONE:
        return BumpResult(current, current, level, tuple(commits), tuple(ignored))

    version = _release_target(current, level)
    if prerelease is not None:
        version = _with_prerelease(current, version, prerelease)
    if compare_versions(version, current) <= 0:
        raise SemverBumpError(f"next version {version} does not have higher precedence than {current}")
    return BumpResult(current, version, level, tuple(commits), tuple(ignored))
