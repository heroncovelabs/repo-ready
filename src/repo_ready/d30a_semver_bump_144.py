"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-144). ``plan_bump`` takes the current
version and a sequence of commit titles such as ``feat(api)!: drop v1`` and
returns the next version:

- A ``!`` after the type/scope marks a breaking change (major bump).
- ``feat`` is a minor bump; ``fix``, ``perf`` and ``revert`` are patch bumps.
- ``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``style`` and ``test``
  do not trigger a release. Any other type is rejected.
- When no title triggers a release the current version is returned unchanged.
- The bump level is the highest level among all titles, so the result does
  not depend on title order.

Prerelease handling follows the usual "finalize before bumping" rule: a
prerelease such as ``1.2.0-rc.1`` already reserves ``1.2.0``, so a patch or
minor bump releases ``1.2.0`` and only a breaking change moves to ``2.0.0``.
Passing ``prerelease="rc"`` produces ``<target>-rc.1``, or increments the
counter (``rc.1`` -> ``rc.2``) when the current version is already an ``rc``
prerelease of the same target. A prerelease that would not sort above the
current version (``1.2.0-rc.1`` -> ``1.2.0-beta.1``) is rejected. Build
metadata is never carried over to the next version.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "BumpLevel",
    "BumpPlan",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "compare_versions",
    "parse_commit_title",
    "parse_version",
    "plan_bump",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_CONTROL = r"\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_VISIBLE = rf"[^\s{_CONTROL}]"
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_VISIBLE}(?:[^{_CONTROL}]*{_VISIBLE})?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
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
    "revert": BumpLevel.PATCH,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Use ``parse_version`` to build one from text."""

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
        if not self.prerelease:
            return self.core, (1,)
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return self.core, (0, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        return BumpLevel.MAJOR if self.breaking else _TYPE_LEVELS[self.type]


@dataclass(frozen=True)
class BumpPlan:
    """The outcome of ``plan_bump``."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[CommitTitle, ...]


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix or whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version: {text!r}")
    prerelease = match["prerelease"]
    build = match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def compare_versions(left: Version, right: Version) -> int:
    """Return -1, 0 or 1 comparing ``left`` and ``right`` by SemVer precedence."""
    left_key, right_key = left.precedence_key(), right.precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def parse_commit_title(title: object) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    commit_type = match["type"].lower()
    if commit_type not in _TYPE_LEVELS:
        raise SemverBumpError(f"unknown commit type {match['type']!r} in {title!r}")
    return CommitTitle(commit_type, match["scope"], match["breaking"] is not None, match["description"])


def _release_target(current: Version, level: BumpLevel) -> Version:
    major, minor, patch = current.core
    if current.prerelease:
        # The prerelease already reserves its core version; only bump past it
        # when the requested level is higher than what that core implies.
        if level is BumpLevel.MAJOR and (minor or patch):
            return Version(major + 1, 0, 0)
        if level is BumpLevel.MINOR and patch:
            return Version(major, minor + 1, 0)
        return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _prerelease_target(current: Version, target: Version, label: str) -> Version:
    counter = 1
    previous = current.prerelease
    if target.core == current.core and len(previous) == 2 and previous[0] == label and previous[1].isdigit():
        counter = int(previous[1]) + 1
    candidate = Version(*target.core, prerelease=(label, str(counter)))
    if compare_versions(candidate, current) <= 0:
        raise SemverBumpError(f"prerelease {candidate} does not sort above current version {current}")
    return candidate


def plan_bump(current: Version | str, titles: Sequence[str], prerelease: str | None = None) -> BumpPlan:
    """Compute the next version for ``current`` given conventional commit ``titles``."""
    # Round-trip Version instances through the parser so hand-built ones are validated too.
    version = parse_version(str(current) if isinstance(current, Version) else current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Sequence):
        raise SemverBumpError("titles must be a sequence of strings")
    if prerelease is not None and (not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None

    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        next_version = version
    else:
        target = _release_target(version, level)
        next_version = target if prerelease is None else _prerelease_target(version, target, prerelease)
    return BumpPlan(version, next_version, level, tuple(commits))
