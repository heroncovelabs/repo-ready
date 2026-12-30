"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-044). ``next_version`` takes the current
version and an iterable of commit titles such as ``feat(api)!: drop v1`` and
returns a :class:`BumpResult`:

- ``feat`` triggers a minor bump, ``fix`` and ``perf`` a patch bump, a ``!``
  after the type/scope a major bump; the other conventional types
  (``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``,
  ``style``, ``test``) do not release anything.
- The bump level is the highest level of any commit, so it does not depend
  on the order of the titles. ``drivers`` lists the commits at that level in
  input order.
- With ``prerelease="rc"`` the result is a prerelease on that channel
  (``1.3.0-rc.1``). A current prerelease whose base already covers the bump
  only has its counter advanced (``1.3.0-rc.1`` -> ``1.3.0-rc.2``); without a
  channel it graduates to its base release (``1.3.0-rc.2`` -> ``1.3.0``).
- When no commit warrants a release the current version is returned
  unchanged (``changed`` is False).
- Build metadata on the current version is ignored and never emitted.

Validation is strict: versions must match SemVer 2.0.0 exactly (no ``v``
prefix, no leading zeros, no surrounding whitespace), titles must match
``type(scope)!: description`` exactly with a known type, and a result that
would not have higher precedence than the current version (for example
switching from ``rc`` back to ``beta``) is refused. Every failure raises
:class:`SemverBumpError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "Commit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_CHANNEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[0-9A-Za-z][0-9A-Za-z._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\s\x00-\x1f\x7f](?:[^\x00-\x1f\x7f]*[^\s\x00-\x1f\x7f])?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or bump options."""


class BumpLevel(IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "build": BumpLevel.NONE,
    "chore": BumpLevel.NONE,
    "ci": BumpLevel.NONE,
    "docs": BumpLevel.NONE,
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "refactor": BumpLevel.NONE,
    "revert": BumpLevel.NONE,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}


def _check_number(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise SemverBumpError(f"{name} must be a tuple of strings, got {values!r}")
    for value in values:
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise SemverBumpError(f"invalid {name} identifier {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``str()`` gives its canonical form."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_number("major", self.major)
        _check_number("minor", self.minor)
        _check_number("patch", self.patch)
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
        """Return a sort key implementing SemVer precedence (build ignored)."""
        if not self.prerelease:
            release: tuple = (1,)
        else:
            release = (0,) + tuple(
                (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
            )
        return (self.major, self.minor, self.patch, release)


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        """Release impact of this commit."""
        return BumpLevel.MAJOR if self.breaking else _TYPE_LEVELS[self.type]


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`next_version`."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[Commit, ...]
    drivers: tuple[Commit, ...]

    @property
    def changed(self) -> bool:
        """True when a new version should be released."""
        return self.next != self.current


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid SemVer 2.0.0 version {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> Commit:
    """Parse a conventional commit title such as ``fix(cli)!: reject empty``."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title {title!r}")
    commit_type = match.group("type")
    if commit_type not in _TYPE_LEVELS:
        raise SemverBumpError(f"unknown commit type {commit_type!r} in {title!r}")
    return Commit(
        type=commit_type,
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _parse_titles(titles: Iterable[str]) -> tuple[Commit, ...]:
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    try:
        items = list(titles)
    except TypeError:
        raise SemverBumpError(f"titles must be an iterable of strings, got {type(titles).__name__}") from None
    commits = []
    for index, title in enumerate(items):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
    return tuple(commits)


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest release impact among ``titles`` (NONE when empty)."""
    return max((commit.level for commit in _parse_titles(titles)), default=BumpLevel.NONE)


def _bump_release(version: Version, level: BumpLevel) -> Version:
    """Return the release a ``level`` bump of ``version`` targets."""
    major, minor, patch = version.major, version.minor, version.patch
    if version.prerelease:
        # The prerelease already targets its base; only bump past it if the
        # base does not cover the requested level.
        covered = (
            level == BumpLevel.PATCH
            or (level == BumpLevel.MINOR and patch == 0)
            or (level == BumpLevel.MAJOR and minor == 0 and patch == 0)
        )
        if covered:
            return Version(major, minor, patch)
    if level == BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level == BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _with_channel(current: Version, target: Version, channel: str) -> Version:
    """Return ``target`` as the next prerelease on ``channel``."""
    same_base = (current.major, current.minor, current.patch) == (target.major, target.minor, target.patch)
    pre = current.prerelease
    if same_base and len(pre) == 2 and pre[0] == channel and pre[1].isdigit():
        counter = int(pre[1]) + 1
    else:
        counter = 1
    return Version(target.major, target.minor, target.patch, (channel, str(counter)))


def next_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the version that follows ``current`` given commit ``titles``.

    ``prerelease`` names a prerelease channel (``alpha``, ``rc``...); it must
    start with a letter and contain only ``[0-9A-Za-z-]``.
    """
    version = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None and (not isinstance(prerelease, str) or _CHANNEL_RE.fullmatch(prerelease) is None):
        raise SemverBumpError(f"invalid prerelease channel {prerelease!r}")
    commits = _parse_titles(titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    drivers = tuple(commit for commit in commits if commit.level == level) if level else ()
    if level == BumpLevel.NONE:
        return BumpResult(version, version, level, commits, drivers)

    target = _bump_release(version, level)
    if prerelease is not None:
        target = _with_channel(version, target, prerelease)
    if target.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"next version {target} would not be greater than {version}")
    return BumpResult(version, target, level, commits, drivers)
