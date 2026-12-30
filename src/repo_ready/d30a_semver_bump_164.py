"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``plan_bump`` takes the current version and an
iterable of conventional commit titles (``type(scope)!: description``) and
returns the bump level plus the next version:

- ``type!:`` (any type with ``!``) is a breaking change -> major bump.
- ``feat:`` -> minor bump.
- ``fix:`` -> patch bump.
- Any other well-formed type (``docs``, ``chore``, ...) -> no bump.

When the current version is a prerelease, a bump that its release already
covers finalises it (``1.2.0-rc.1`` + ``fix`` -> ``1.2.0``). Passing a
``prerelease`` label produces a prerelease of the target instead, continuing
the counter when the label matches (``1.2.0-rc.1`` -> ``1.2.0-rc.2``).
Build metadata is ignored for precedence and dropped from results.

Malformed input raises ``SemverBumpError`` (a ``ValueError``); values of the
wrong type raise ``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpPlan",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "classify_commit",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "plan_bump",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\s\x00-\x1f\x7f](?:[^\x00-\x1f\x7f]*[^\s\x00-\x1f\x7f])?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from none to major."""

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

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative, got {value}")
        for name, pattern in (("prerelease", _PRERELEASE_ID), ("build", _BUILD_ID)):
            parts = getattr(self, name)
            if not isinstance(parts, tuple):
                raise TypeError(f"{name} must be a tuple of strings")
            for part in parts:
                if not isinstance(part, str) or re.fullmatch(pattern, part) is None:
                    raise SemverBumpError(f"malformed {name} identifier: {part!r}")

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
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpPlan:
    """Outcome of ``plan_bump``: the level and the versions on either side."""

    current: Version
    next: Version
    level: BumpLevel
    triggers: tuple[CommitTitle, ...]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"malformed version: {text!r}")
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
    """Parse ``type(scope)!: description``; the type is normalised to lower case."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def classify_commit(commit: CommitTitle) -> BumpLevel:
    """Return the bump level a single commit requires."""
    if commit.breaking:
        return BumpLevel.MAJOR
    if commit.type == "feat":
        return BumpLevel.MINOR
    if commit.type == "fix":
        return BumpLevel.PATCH
    return BumpLevel.NONE


def _coerce_version(current: str | Version) -> Version:
    if isinstance(current, Version):
        return current
    return parse_version(current)


def _parse_titles(titles: Iterable[str]) -> list[CommitTitle]:
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    commits = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
    return commits


def _release_target(current: Version, level: BumpLevel) -> Version:
    """The release the bump leads to, reusing a prerelease's core if it covers the level."""
    pending = bool(current.prerelease)
    if level is BumpLevel.MAJOR:
        if pending and current.minor == 0 and current.patch == 0:
            return current.core
        return Version(current.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if pending and current.patch == 0:
            return current.core
        return Version(current.major, current.minor + 1, 0)
    if pending:
        return current.core
    return Version(current.major, current.minor, current.patch + 1)


def _prerelease_of(target: Version, current: Version, label: str) -> Version:
    previous = current.prerelease
    if (
        target == current.core
        and len(previous) == 2
        and previous[0] == label
        and previous[1].isdigit()
    ):
        counter = int(previous[1]) + 1
    else:
        counter = 1
    return Version(target.major, target.minor, target.patch, (label, str(counter)))


def plan_bump(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpPlan:
    """Compute the bump level and next version for ``titles`` since ``current``.

    ``triggers`` holds the commits at the winning level, in input order. With
    no releasable commits (including an empty ``titles``) the version is
    returned unchanged.
    """
    version = _coerce_version(current)
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, got {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"malformed prerelease label: {prerelease!r}")

    commits = _parse_titles(titles)
    levels = [classify_commit(commit) for commit in commits]
    level = max(levels, default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpPlan(current=version, next=version, level=level, triggers=())

    target = _release_target(version, level)
    if prerelease is not None:
        target = _prerelease_of(target, version, prerelease)
    if target.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"next version {target} would not be greater than {version}")
    triggers = tuple(commit for commit, lvl in zip(commits, levels) if lvl is level)
    return BumpPlan(current=version, next=target, level=level, triggers=triggers)


def next_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> str:
    """Return the next version string; see ``plan_bump``."""
    return str(plan_bump(current, titles, prerelease=prerelease).next)
