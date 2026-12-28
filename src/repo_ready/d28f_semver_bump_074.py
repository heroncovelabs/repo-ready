"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns the
next version:

- ``type!`` marks a breaking change and bumps MAJOR.
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH.
- Any other well-formed type (``docs``, ``chore``, ...) does not bump.
- The strongest bump wins, so the result does not depend on title order.
- No releasable titles (including an empty iterable) leave the version as is.

When the current version is a prerelease, its core version is reused if it
already covers the requested bump (``1.3.0-rc.1`` + ``fix`` -> ``1.3.0``).
Passing ``prerelease="rc"`` produces ``<core>-rc.N``, incrementing ``N`` when
the core and identifier are unchanged. Build metadata is always dropped. A
result that would not have higher precedence than the current version is
rejected.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<breaking>!)?: (?P<description>\S.*)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or bump requests."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (*self.core, not self.prerelease, identifiers)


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
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the strongest bump required by ``titles``."""
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of strings, not a string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            parsed = parse_commit_title(title)
        except (TypeError, SemverBumpError) as exc:
            raise type(exc)(f"titles[{index}]: {exc}") from None
        level = max(level, parsed.level)
    return level


def _implied_level(core: tuple[int, int, int]) -> BumpLevel:
    """Strongest bump a prerelease of ``core`` already stands for."""
    _, minor, patch = core
    if patch:
        return BumpLevel.PATCH
    if minor:
        return BumpLevel.MINOR
    return BumpLevel.MAJOR


def _bump_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    if current.prerelease and level <= _implied_level(current.core):
        return current.core
    major, minor, patch = current.core
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given ``titles``."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or a string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a string or None")
        if not _LABEL_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease identifier: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    core = _bump_core(current, level)
    labels: tuple[str, ...] = ()
    if prerelease is not None:
        counter = 1
        previous = current.prerelease
        if (
            core == current.core
            and len(previous) == 2
            and previous[0] == prerelease
            and previous[1].isdigit()
        ):
            counter = int(previous[1]) + 1
        labels = (prerelease, str(counter))

    result = Version(*core, prerelease=labels)
    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"{result} would not be newer than {current}")
    return result
