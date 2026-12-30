"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Commit titles follow ``type(scope)!: description``:

- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH; any other type
  (``docs``, ``chore``, ...) does not bump.
- ``!`` after the type/scope marks a breaking change and bumps MAJOR.
- The highest bump across all titles wins; titles are order independent.

``next_version`` handles prereleases:

- With ``prerelease="rc"`` the result is ``<core>-rc.N``. When the current
  version is already a prerelease of the same core and label, ``N`` is
  incremented; otherwise it starts at 1.
- Without ``prerelease`` a current prerelease is finalised to its core.
- A current prerelease core already contains the bump it was cut for
  (``1.2.0-rc.1`` implies MINOR), so the core only moves when the commits
  require a larger bump than that.
- With no bumping commits the current version is returned unchanged.

Build metadata is accepted on input and dropped from computed versions.
Malformed versions, titles or labels raise ``ValueError``; wrong types raise
``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "BumpLevel",
    "CommitTitle",
    "Version",
    "bump_level",
    "next_version",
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
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\s](?:[^\r\n]*[^\s])?)"
)


class BumpLevel(enum.IntEnum):
    """Size of a version bump, ordered from smallest to largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _check_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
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
    """A SemVer 2.0.0 version. Use ``precedence_key`` for ordering."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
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
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        identifiers = tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease)
        return (self.major, self.minor, self.patch, 0, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        """The bump this commit requires on its own."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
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


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is normalised to lowercase."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"malformed conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the largest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"commit {index}: {exc}") from None
        level = max(level, commit.level)
    return level


def _bump_core(version: Version, level: BumpLevel) -> Version:
    if level is BumpLevel.MAJOR:
        return Version(version.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def _implied_level(core: Version) -> BumpLevel:
    if core.patch:
        return BumpLevel.PATCH
    if core.minor:
        return BumpLevel.MINOR
    return BumpLevel.MAJOR


def _next_prerelease(current: Version, core: Version, label: str) -> tuple[str, ...]:
    previous = current.prerelease
    if current.core == core and previous and previous[0] == label:
        if len(previous) == 1:
            return (label, "1")
        if len(previous) == 2 and previous[1].isdigit():
            return (label, str(int(previous[1]) + 1))
    return (label, "1")


def next_version(
    current: Union[Version, str],
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that should follow ``current`` given commit ``titles``.

    Raises ``ValueError`` if the computed version would not have higher
    precedence than ``current`` (for example switching from ``beta`` to
    ``alpha`` on the same core).
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, got {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise ValueError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    if current.prerelease and level <= _implied_level(current.core):
        core = current.core
    else:
        core = _bump_core(current, level)

    if prerelease is None:
        result = core
    else:
        result = Version(core.major, core.minor, core.patch, _next_prerelease(current, core, prerelease))

    if result.precedence_key() <= current.precedence_key():
        raise ValueError(f"next version {result} does not follow {current}")
    return result
