"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and the
commit titles released since it, and returns a ``BumpResult``:

- ``feat`` commits bump MINOR; ``fix`` and ``perf`` commits bump PATCH; any
  type marked breaking with ``!`` (``feat!: ...``, ``fix(api)!: ...``) bumps
  MAJOR. Other types (``docs``, ``chore``, ...) do not trigger a release.
- With no releasable commits (including an empty title list) the version is
  returned unchanged.
- A prerelease current version is finalised the way ``npm version`` does it:
  ``1.2.0-rc.1`` plus a MINOR bump becomes ``1.2.0``, plus a MAJOR bump
  becomes ``2.0.0``.
- Passing ``prerelease="rc"`` produces ``<target>-rc.1``, or increments the
  counter when the current version is already ``<target>-rc.N``. A label that
  would sort below the current version is refused.
- Build metadata of the current version is dropped.

Every malformed input raises ``SemverBumpError`` (a ``ValueError``); titles
must match ``type(scope)!: description`` exactly, on a single line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from functools import cmp_to_key
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "bump_level",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "sort_versions",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is invalid."""


class BumpLevel(IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_number(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SemverBumpError(f"{name} must be a non-negative integer")


def _check_identifiers(name: str, value: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(value, tuple):
        raise SemverBumpError(f"{name} must be a tuple of strings")
    for identifier in value:
        if not isinstance(identifier, str) or pattern.fullmatch(identifier) is None:
            raise SemverBumpError(f"{name} contains an invalid identifier")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``prerelease`` and ``build`` hold dot-separated parts."""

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

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise SemverBumpError("version must be a string")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError("version is not a valid SemVer 2.0.0 string")
        prerelease = match["prerelease"]
        build = match["build"]
        return cls(
            int(match["major"]),
            int(match["minor"]),
            int(match["patch"]),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title; ``type`` is lower-cased."""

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
    """Outcome of ``next_version``; ``triggers`` keeps input order."""

    current: Version
    next: Version
    level: BumpLevel
    triggers: tuple[CommitTitle, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; scope and ``!`` are optional."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    # isprintable() refuses tabs, line separators and other control characters.
    if match is None or not title.isprintable():
        raise SemverBumpError("commit title is not a conventional commit title")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def _parse_titles(titles: Iterable[str]) -> list[CommitTitle]:
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    commits = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None
    return commits


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest release impact among ``titles`` (``NONE`` if empty)."""
    return max((commit.level for commit in _parse_titles(titles)), default=BumpLevel.NONE)


def _compare_identifiers(a: str, b: str) -> int:
    a_numeric, b_numeric = a.isdigit(), b.isdigit()
    if a_numeric and b_numeric:
        return (int(a) > int(b)) - (int(a) < int(b))
    if a_numeric != b_numeric:
        return -1 if a_numeric else 1
    return (a > b) - (a < b)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    core_a, core_b = (a.major, a.minor, a.patch), (b.major, b.minor, b.patch)
    if core_a != core_b:
        return -1 if core_a < core_b else 1
    if not a.prerelease or not b.prerelease:
        return (not a.prerelease) - (not b.prerelease)
    for id_a, id_b in zip(a.prerelease, b.prerelease):
        result = _compare_identifiers(id_a, id_b)
        if result:
            return result
    return (len(a.prerelease) > len(b.prerelease)) - (len(a.prerelease) < len(b.prerelease))


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort ascending by precedence; equal-precedence versions order by their text."""

    def compare(a: Version, b: Version) -> int:
        return compare_versions(a, b) or (str(a) > str(b)) - (str(a) < str(b))

    return sorted(versions, key=cmp_to_key(compare))


def _release_target(current: Version, level: BumpLevel) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    if current.prerelease:
        # The prerelease already stands for the bump when lower parts are zero.
        if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
            return Version(major, minor, patch)
        if level is BumpLevel.MINOR and patch == 0:
            return Version(major, minor, patch)
        if level is BumpLevel.PATCH:
            return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _prerelease_of(current: Version, target: Version, label: str) -> Version:
    same_core = (current.major, current.minor, current.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    counter = 1
    if same_core and current.prerelease[:1] == (label,):
        rest = current.prerelease[1:]
        if len(rest) == 1 and rest[0].isdigit():
            counter = int(rest[0]) + 1
        elif rest:
            raise SemverBumpError("current prerelease has no numeric counter to increment")
    candidate = Version(target.major, target.minor, target.patch, (label, str(counter)))
    if compare_versions(candidate, current) <= 0:
        raise SemverBumpError("prerelease label would not sort above the current version")
    return candidate


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the version that follows ``current`` given the commit ``titles``."""
    if isinstance(current, str):
        current = Version.parse(current)
    elif not isinstance(current, Version):
        raise SemverBumpError("current must be a Version or a version string")
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError("prerelease label must be a single non-numeric identifier")

    commits = _parse_titles(titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, ())

    triggers = tuple(commit for commit in commits if commit.level is level)
    target = _release_target(current, level)
    if prerelease is not None:
        target = _prerelease_of(current, target, prerelease)
    return BumpResult(current, target, level, triggers)
