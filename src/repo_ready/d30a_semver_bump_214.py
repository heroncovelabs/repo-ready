"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Commit titles follow the Conventional Commits header
form ``type(scope)!: description``:

- a ``!`` before the colon marks a breaking change and bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- any other well-formed type (``docs``, ``chore``, ...) is not releasable.

``next_version`` applies the highest level found. With no releasable commit
the current version is returned unchanged. A prerelease current version is
finalised when its release already covers the bump (``1.2.0-rc.1`` plus a
``feat`` gives ``1.2.0``), otherwise the release is bumped first. Passing
``prerelease="rc"`` produces ``X.Y.Z-rc.N``, incrementing ``N`` when the
current version is already an ``rc`` prerelease of the same release. The
result must have higher precedence than the current version; build metadata
is never carried over.

Malformed versions, titles and identifiers raise ``SemverBumpError``.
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
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_IDENT}(?:\.{_PRERELEASE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRERELEASE_IDENT_RE = re.compile(_PRERELEASE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_PRERELEASE_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(IntEnum):
    """Release significance, ordered so ``max`` picks the strongest bump."""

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
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    @property
    def release(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.release)
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit header."""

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
        raise SemverBumpError(f"{field} must be a tuple of strings")
    for ident in identifiers:
        if not isinstance(ident, str) or pattern.fullmatch(ident) is None:
            raise SemverBumpError(f"invalid {field} identifier: {ident!r}")


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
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


def parse_commit_title(title: str) -> CommitTitle:
    """Parse a ``type(scope)!: description`` header; the type is case-insensitive."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"invalid conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the strongest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
        level = max(level, commit.level)
    return level


def _precedence_key(version: Version) -> tuple:
    # A release outranks any of its prereleases; numeric identifiers rank
    # below alphanumeric ones and compare numerically.
    if not version.prerelease:
        return version.release, (1,)
    idents = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in version.prerelease)
    return version.release, (0, idents)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    key_a, key_b = _precedence_key(a), _precedence_key(b)
    return (key_a > key_b) - (key_a < key_b)


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort ascending by precedence; equal-precedence ties sort by their text."""
    return sorted(versions, key=lambda v: (_precedence_key(v), str(v)))


def _target_release(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.release
    if current.prerelease:
        covered = (
            level == BumpLevel.PATCH
            or (level == BumpLevel.MINOR and patch == 0)
            or (level == BumpLevel.MAJOR and minor == 0 and patch == 0)
        )
        if covered:
            return major, minor, patch
    if level == BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level == BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version following ``current`` for the given commit titles."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise SemverBumpError("current must be a version string or Version")
    if prerelease is not None and (
        not isinstance(prerelease, str) or _PRERELEASE_LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level == BumpLevel.NONE:
        return current

    release = _target_release(current, level)
    if prerelease is None:
        result = Version(*release)
    else:
        counter = 1
        if current.release == release and current.prerelease[:1] == (prerelease,):
            rest = current.prerelease[1:]
            if len(rest) == 1 and rest[0].isdigit():
                counter = int(rest[0]) + 1
        result = Version(*release, prerelease=(prerelease, str(counter)))

    if compare_versions(result, current) <= 0:
        raise SemverBumpError(f"next version {result} would not be greater than {current}")
    return result
