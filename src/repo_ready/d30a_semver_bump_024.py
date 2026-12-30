"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of conventional commit titles (``type(scope)!: description``) and
returns the next version:

- ``feat`` bumps the minor version, ``fix`` and ``perf`` bump the patch
  version, any other type does not trigger a release.
- A ``!`` after the type/scope marks a breaking change and bumps the major
  version.
- When no title warrants a release, the current version is returned unchanged.
- With ``channel`` set (for example ``"rc"``) the result is a prerelease
  ``X.Y.Z-channel.N``. Repeated prereleases of the same target increment ``N``;
  a prerelease is only re-targeted when the commits need a bigger bump than it
  already carries.
- Build metadata is dropped from every computed version.

The bump level is the maximum over all titles, so the result does not depend
on the order of the titles. Malformed versions, titles and channels raise
``ValueError``; values of the wrong type raise ``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "CommitTitle",
    "Version",
    "bump_for_titles",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_CHANNEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9._/-]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class Bump(enum.IntEnum):
    """Release level, ordered so the largest pending change wins."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} identifiers must be strings")
        if pattern.fullmatch(value) is None:
            raise ValueError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``str(version)`` gives its canonical form."""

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

    @property
    def core(self) -> Version:
        """The release version without prerelease or build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title; ``type`` is lower-cased."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        """The release level this commit requires on its own."""
        if self.breaking:
            return Bump.MAJOR
        if self.type in _MINOR_TYPES:
            return Bump.MINOR
        if self.type in _PATCH_TYPES:
            return Bump.PATCH
        return Bump.NONE


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid SemVer version: {text!r}")
    prerelease = match["prerelease"]
    build = match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> CommitTitle:
    """Parse a single-line conventional commit title."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title) if title.isprintable() else None
    if match is None:
        raise ValueError(f"invalid conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_for_titles(titles: Iterable[str]) -> Bump:
    """Return the largest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    bump = Bump.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"titles[{index}]: {exc}") from None
        bump = max(bump, commit.bump)
    return bump


def _apply(core: Version, bump: Bump) -> Version:
    if bump is Bump.MAJOR:
        return Version(core.major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(core.major, core.minor + 1, 0)
    if bump is Bump.PATCH:
        return Version(core.major, core.minor, core.patch + 1)
    return core


def _carried_bump(core: Version) -> Bump:
    """The bump a prerelease of ``core`` already represents."""
    if core.patch:
        return Bump.PATCH
    if core.minor:
        return Bump.MINOR
    return Bump.MAJOR


def _target(current: Version, bump: Bump) -> Version:
    if not current.prerelease:
        return _apply(current, bump)
    core = current.core
    return core if bump <= _carried_bump(core) else _apply(core, bump)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    channel: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``.

    ``channel`` selects a prerelease such as ``"rc"``; ``None`` makes a release.
    Raises ``ValueError`` when the requested prerelease would not have higher
    precedence than ``current`` (for example ``1.0.0-rc.1`` to ``beta``).
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if channel is not None:
        if not isinstance(channel, str):
            raise TypeError(f"channel must be a string, got {type(channel).__name__}")
        if _CHANNEL_RE.fullmatch(channel) is None:
            raise ValueError(f"invalid prerelease channel: {channel!r}")

    bump = bump_for_titles(titles)
    if bump is Bump.NONE:
        return current
    target = _target(current, bump)
    if channel is None:
        return target

    counter = 1
    pre = current.prerelease
    if target == current.core and len(pre) == 2 and pre[0] == channel and pre[1].isdigit():
        counter = int(pre[1]) + 1
    result = Version(target.major, target.minor, target.patch, (channel, str(counter)))
    if result.precedence_key() <= current.precedence_key():
        raise ValueError(f"prerelease {result} does not follow {current}")
    return result


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort versions by SemVer precedence, breaking ties on build metadata."""
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable, not a single string")
    parsed = [parse_version(v) if isinstance(v, str) else v for v in versions]
    for version in parsed:
        if not isinstance(version, Version):
            raise TypeError(f"versions must be Version or string, got {type(version).__name__}")
    return sorted(parsed, key=lambda v: (v.precedence_key(), v.build))
