"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-174). ``next_version`` takes the current
version and an iterable of commit titles and returns a ``BumpResult``.

Bump rules:

- ``type!: ...`` (any type with ``!``) is a breaking change -> major bump.
  While the major version is ``0`` (initial development) a breaking change
  bumps the minor version instead.
- ``feat`` -> minor bump; ``fix`` and ``perf`` -> patch bump; any other
  well-formed type (``docs``, ``chore``, ...) does not trigger a release.
- With no release-worthy commits the version is returned unchanged.

Prerelease handling:

- If the current version is a prerelease, its ``MAJOR.MINOR.PATCH`` is the
  pending release. A bump that the pending release already covers reuses it
  (``1.2.0-rc.1`` + ``fix`` -> ``1.2.0``); a larger bump moves past it
  (``1.2.1-rc.1`` + ``feat`` -> ``1.3.0``).
- ``prerelease="rc"`` produces ``<target>-rc.N``. ``N`` continues the
  current ``rc`` series when it targets the same release, else starts at 1.
- The result always has higher precedence than the current version; a
  prerelease channel that would sort lower raises ``ValueError``.
- Build metadata of the current version is dropped from the result.

Titles must match ``type(scope)!: description`` in full: lowercase type,
optional non-empty scope, a single space after the colon, and a description
without control characters or surrounding whitespace.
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
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUM = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"({_NUM})\.({_NUM})\.({_NUM})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_CHANNEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[a-z][a-z0-9]*)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\x00-\x20\x7f](?:[^\x00-\x1f\x7f]*[^\x00-\x20\x7f])?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class BumpLevel(enum.IntEnum):
    """Size of a version bump, ordered so ``max`` picks the largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version with prerelease and build identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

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


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``commits`` and ``ignored`` keep input order."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]
    ignored: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _check_identifiers(field: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{field} must be a tuple of strings")
    for part in identifiers:
        if not isinstance(part, str):
            raise TypeError(f"{field} identifiers must be strings")
        if pattern.fullmatch(part) is None:
            raise ValueError(f"invalid {field} identifier: {part!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse ``type(scope)!: description``; raise ``ValueError`` if malformed."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match["type"],
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_level(commits: Iterable[ConventionalCommit]) -> BumpLevel:
    """Return the largest bump required by ``commits`` (``NONE`` if empty)."""
    return max((commit.level for commit in commits), default=BumpLevel.NONE)


def _parse_titles(
    titles: Iterable[str], strict: bool
) -> tuple[tuple[ConventionalCommit, ...], tuple[str, ...]]:
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    commits: list[ConventionalCommit] = []
    ignored: list[str] = []
    for index, title in enumerate(titles):
        if not isinstance(title, str):
            raise TypeError(f"commit title #{index} must be a string")
        try:
            commits.append(parse_commit_title(title))
        except ValueError:
            if strict:
                raise ValueError(
                    f"commit title #{index} is not a conventional commit: {title!r}"
                ) from None
            ignored.append(title)
    return tuple(commits), tuple(ignored)


def _release_target(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    if major == 0 and level is BumpLevel.MAJOR:
        level = BumpLevel.MINOR
    if current.prerelease and (
        level is BumpLevel.PATCH
        or (level is BumpLevel.MINOR and patch == 0)
        or (level is BumpLevel.MAJOR and minor == 0 and patch == 0)
    ):
        return major, minor, patch
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def _next_prerelease_number(current: Version, target: tuple[int, int, int], channel: str) -> int:
    same_release = (current.major, current.minor, current.patch) == target
    if not same_release or not current.prerelease or current.prerelease[0] != channel:
        return 1
    if len(current.prerelease) == 2 and current.prerelease[1].isdigit():
        return int(current.prerelease[1]) + 1
    return 1


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Compute the next version after ``current`` for the given commit titles.

    ``prerelease`` names a channel such as ``"rc"``; ``strict=False`` collects
    malformed titles in ``BumpResult.ignored`` instead of raising.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or a version string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a string or None")
        if _CHANNEL_RE.fullmatch(prerelease) is None:
            raise ValueError(f"invalid prerelease channel: {prerelease!r}")

    commits, ignored = _parse_titles(titles, strict)
    level = bump_level(commits)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, commits, ignored)

    target = _release_target(current, level)
    if prerelease is None:
        candidate = Version(*target)
    else:
        number = _next_prerelease_number(current, target, prerelease)
        candidate = Version(*target, prerelease=(prerelease, str(number)))
    if candidate.precedence_key() <= current.precedence_key():
        raise ValueError(f"next version {candidate} does not sort after current version {current}")
    return BumpResult(current, candidate, level, commits, ignored)
