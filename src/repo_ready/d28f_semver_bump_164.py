"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Rules (variant d28f-164):

- Commit titles must follow ``type(scope)!: description``. A ``!`` marks a
  breaking change (major bump), ``feat`` is a minor bump, ``fix`` and
  ``perf`` are patch bumps and every other type does not trigger a release.
- The bump is the highest level found, so the order of titles never changes
  the result.
- When no title triggers a release, the current version is returned as is.
- A prerelease version that already covers the pending bump is promoted
  instead of bumped again (``1.1.0-rc.2`` + ``feat`` -> ``1.1.0``).
- Asking for a prerelease label produces ``<next>-<label>.1`` or increments
  the counter when the current version already carries that label on the
  same base (``1.1.0-rc.1`` -> ``1.1.0-rc.2``).
- Build metadata is never carried over, and the result must have a higher
  precedence than the current version.

Malformed input raises ``TypeError`` (wrong type) or ``SemverBumpError``
(bad value); nothing is silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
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

_NUMBER = r"0|[1-9][0-9]*"
_IDENTIFIER = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"^(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    rf"(?:\+(?P<build>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?\Z"
)
_IDENTIFIER_RE = re.compile(rf"^{_IDENTIFIER}\Z")
_NUMERIC_RE = re.compile(r"^[0-9]+\Z")
_TITLE_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s][^()]*)\))?(?P<breaking>!)?: (?P<description>\S.*)\Z"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is malformed."""


class BumpLevel(IntEnum):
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
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            identifiers = getattr(self, name)
            if not isinstance(identifiers, tuple):
                raise TypeError(f"{name} must be a tuple of strings")
            for identifier in identifiers:
                if not isinstance(identifier, str) or not _IDENTIFIER_RE.match(identifier):
                    raise SemverBumpError(f"invalid {name} identifier: {identifier!r}")
                if name == "prerelease" and _is_numeric_with_leading_zero(identifier):
                    raise SemverBumpError(f"numeric prerelease identifier has a leading zero: {identifier!r}")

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

    @property
    def precedence(self) -> tuple:
        """Sort key following SemVer 2.0.0 precedence (build metadata ignored)."""
        if not self.prerelease:
            release_rank: tuple = (1,)
        else:
            release_rank = (
                0,
                tuple((0, int(part), "") if _NUMERIC_RE.match(part) else (1, 0, part) for part in self.prerelease),
            )
        return (self.major, self.minor, self.patch, release_rank)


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


def _is_numeric_with_leading_zero(identifier: str) -> bool:
    return bool(_NUMERIC_RE.match(identifier)) and len(identifier) > 1 and identifier.startswith("0")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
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
    """Parse ``type(scope)!: description`` into a ``CommitTitle``."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.match(title)
    if match is None or title != title.strip():
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump level required by ``titles``."""
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of strings, not a single string")
    return max((parse_commit_title(title).level for title in titles), default=BumpLevel.NONE)


def _release_target(current: Version, level: BumpLevel) -> Version:
    """Return the release version that ships a change of ``level`` after ``current``."""
    if current.is_prerelease:
        covered = (
            level == BumpLevel.PATCH
            or (level == BumpLevel.MINOR and current.patch == 0)
            or (level == BumpLevel.MAJOR and current.minor == 0 and current.patch == 0)
        )
        if covered:
            return Version(current.major, current.minor, current.patch)
    if level == BumpLevel.MAJOR:
        return Version(current.major + 1, 0, 0)
    if level == BumpLevel.MINOR:
        return Version(current.major, current.minor + 1, 0)
    return Version(current.major, current.minor, current.patch + 1)


def _validate_label(label: str) -> None:
    if not isinstance(label, str):
        raise TypeError(f"prerelease label must be a string, got {type(label).__name__}")
    if not _IDENTIFIER_RE.match(label) or _NUMERIC_RE.match(label):
        raise SemverBumpError(f"prerelease label must be a non-numeric identifier: {label!r}")


def next_version(current: Version | str, titles: Iterable[str], prerelease: str | None = None) -> Version:
    """Return the version that follows ``current`` given the commit ``titles``.

    ``prerelease`` is an optional label such as ``"rc"``; when given, the
    result is a prerelease of the next release instead of the release itself.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None:
        _validate_label(prerelease)
    level = bump_level(titles)
    if level == BumpLevel.NONE:
        return current

    target = _release_target(current, level)
    if prerelease is not None:
        counter = 1
        same_base = (current.major, current.minor, current.patch) == (target.major, target.minor, target.patch)
        if same_base and current.prerelease[:1] == (prerelease,):
            rest = current.prerelease[1:]
            if len(rest) == 1 and _NUMERIC_RE.match(rest[0]):
                counter = int(rest[0]) + 1
        target = Version(target.major, target.minor, target.patch, (prerelease, str(counter)))

    if target.precedence <= current.precedence:
        raise SemverBumpError(f"next version {target} would not be greater than {current}")
    return target
