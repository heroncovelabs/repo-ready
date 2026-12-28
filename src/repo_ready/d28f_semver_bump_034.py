"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-034).

Rules
-----
- A title is ``type[(scope)][!]: description`` with a lowercase ``type``.
  A ``!`` right before the colon marks a breaking change.
- ``!`` (breaking) -> MAJOR, ``feat`` -> MINOR, ``fix`` and ``perf`` -> PATCH.
  Any other valid type (``docs``, ``chore``, ...) does not release.
- The highest level among all titles wins. A major bump resets minor and patch
  to 0; a minor bump resets patch to 0. Build metadata is dropped.
- Stable current version: the bumped core is the next version. With a
  ``prerelease`` channel the result is ``core-channel.1``.
- Prerelease current version ``C-pre``: the core ``C`` is already the pending
  release, so the core is not bumped again.
  * no channel requested: graduate to ``C``;
  * same channel as the current prerelease: increment its counter
    (``C-rc.1`` -> ``C-rc.2``);
  * other channel: start ``C-channel.1``.
- No releasable titles: the result is ``None`` (no release).

Results are independent of the order of the input titles; the commit lists in
the plan are sorted deterministically.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from functools import total_ordering

__all__ = [
    "BumpLevel",
    "BumpPlan",
    "CommitParseError",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "InvalidVersionError",
    "bump_level_for",
    "bump_version",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
]


class SemverBumpError(ValueError):
    """Base class for all errors raised by this module."""


class InvalidVersionError(SemverBumpError):
    """A version string or prerelease channel is not valid SemVer."""


class CommitParseError(SemverBumpError):
    """A commit title or commit record is malformed."""


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_BUILD_ID = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?",
    re.ASCII,
)
_PRE_ID_RE = re.compile(rf"(?:{_PRE_ID})\Z", re.ASCII)
_BUILD_ID_RE = re.compile(rf"(?:{_BUILD_ID})\Z", re.ASCII)
_CHANNEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*\Z", re.ASCII)
_TYPE_RE = re.compile(r"[a-z]+\Z", re.ASCII)
_SCOPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]*\Z", re.ASCII)
_TITLE_RE = re.compile(
    r"([a-z]+)"
    r"(?:\(([A-Za-z0-9][A-Za-z0-9_./-]*)\))?"
    r"(!)?"
    r": "
    r"(\S[^\r\n]*)\Z",
    re.ASCII,
)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise InvalidVersionError(f"{name} must be >= 0, got {value}")
    return value


def _check_identifiers(name: str, value: object, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(value).__name__}")
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if pattern.match(item) is None:
            raise InvalidVersionError(f"invalid {name} identifier: {item!r}")
    return value


def _check_channel(channel: object) -> str | None:
    if channel is None:
        return None
    if not isinstance(channel, str):
        raise TypeError(f"prerelease must be a str or None, not {type(channel).__name__}")
    if _CHANNEL_RE.match(channel) is None:
        raise InvalidVersionError(f"invalid prerelease channel: {channel!r}")
    return channel


@total_ordering
@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Build metadata is ignored for precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return _precedence(self) < _precedence(other)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _precedence(version: Version) -> tuple[tuple[int, int, int], int, tuple]:
    """Sort key: core, then release-above-prerelease, then identifiers."""
    core = (version.major, version.minor, version.patch)
    if not version.prerelease:
        return core, 1, ()
    ids: list[tuple[int, int, str]] = []
    for item in version.prerelease:
        if item.isdigit():
            ids.append((0, int(item), ""))
        else:
            ids.append((1, 0, item))
    return core, 0, tuple(ids)


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise InvalidVersionError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


class BumpLevel(IntEnum):
    """Release level; higher values dominate lower ones."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    description: str
    breaking: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.type, str):
            raise TypeError(f"type must be a str, not {type(self.type).__name__}")
        if _TYPE_RE.match(self.type) is None:
            raise CommitParseError(f"invalid commit type: {self.type!r}")
        if self.scope is not None:
            if not isinstance(self.scope, str):
                raise TypeError(f"scope must be a str or None, not {type(self.scope).__name__}")
            if _SCOPE_RE.match(self.scope) is None:
                raise CommitParseError(f"invalid commit scope: {self.scope!r}")
        if not isinstance(self.description, str):
            raise TypeError(
                f"description must be a str, not {type(self.description).__name__}"
            )
        if not self.description or self.description != self.description.strip():
            raise CommitParseError("description must be non-empty without surrounding spaces")
        if "\n" in self.description or "\r" in self.description:
            raise CommitParseError("description must be a single line")
        if not isinstance(self.breaking, bool):
            raise TypeError(f"breaking must be a bool, not {type(self.breaking).__name__}")


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse ``type[(scope)][!]: description``; raise on anything else."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    match = _TITLE_RE.match(title)
    if match is None:
        raise CommitParseError(f"malformed conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    return ConventionalCommit(commit_type, scope, description, breaking=bang is not None)


_LEVEL_BY_TYPE = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def bump_level_for(commit: ConventionalCommit) -> BumpLevel:
    """Return the release level one commit requires."""
    if not isinstance(commit, ConventionalCommit):
        raise TypeError(f"commit must be a ConventionalCommit, not {type(commit).__name__}")
    if commit.breaking:
        return BumpLevel.MAJOR
    return _LEVEL_BY_TYPE.get(commit.type, BumpLevel.NONE)


def bump_version(
    current: Version,
    level: BumpLevel,
    prerelease: str | None = None,
) -> Version | None:
    """Apply ``level`` to ``current``; ``None`` when ``level`` is NONE."""
    if not isinstance(current, Version):
        raise TypeError(f"current must be a Version, not {type(current).__name__}")
    if not isinstance(level, BumpLevel):
        raise TypeError(f"level must be a BumpLevel, not {type(level).__name__}")
    channel = _check_channel(prerelease)
    if level is BumpLevel.NONE:
        return None

    core = (current.major, current.minor, current.patch)
    if current.prerelease:
        if channel is None:
            return Version(*core)
        if channel == current.prerelease[0] and not current.prerelease[0].isdigit():
            ids = current.prerelease
            if len(ids) == 2 and ids[1].isdigit():
                counter = str(int(ids[1]) + 1)
            else:
                counter = "1"
            return Version(*core, (channel, counter))
        return Version(*core, (channel, "1"))

    if level is BumpLevel.MAJOR:
        core = (current.major + 1, 0, 0)
    elif level is BumpLevel.MINOR:
        core = (current.major, current.minor + 1, 0)
    else:
        core = (current.major, current.minor, current.patch + 1)
    if channel is None:
        return Version(*core)
    return Version(*core, (channel, "1"))


@dataclass(frozen=True)
class BumpPlan:
    """Outcome of ``semver_bump``. Commit tuples are sorted deterministically."""

    current: Version
    level: BumpLevel
    next_version: Version | None
    releasable: tuple[ConventionalCommit, ...]
    ignored: tuple[ConventionalCommit, ...]


def _sort_key(commit: ConventionalCommit) -> tuple[int, str, str, str]:
    return (
        -int(bump_level_for(commit)),
        commit.type,
        commit.scope or "",
        commit.description,
    )


def semver_bump(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpPlan:
    """Plan the next version from ``current`` and the commit ``titles``.

    ``titles`` must be an iterable of strings (not a single string). Every
    title must be a valid conventional commit title; one bad title raises
    ``CommitParseError`` and nothing is returned.
    """
    if isinstance(current, str):
        current = parse_version(current)
    if not isinstance(current, Version):
        raise TypeError(f"current must be a Version or str, not {type(current).__name__}")
    if isinstance(titles, (str, bytes, bytearray)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str")
    channel = _check_channel(prerelease)

    commits: list[ConventionalCommit] = []
    for title in titles:
        commits.append(parse_commit_title(title))

    releasable = sorted(
        (c for c in commits if bump_level_for(c) is not BumpLevel.NONE), key=_sort_key
    )
    ignored = sorted(
        (c for c in commits if bump_level_for(c) is BumpLevel.NONE), key=_sort_key
    )
    level = max((bump_level_for(c) for c in releasable), default=BumpLevel.NONE)
    next_version = bump_version(current, level, channel)
    return BumpPlan(
        current=current,
        level=level,
        next_version=next_version,
        releasable=tuple(releasable),
        ignored=tuple(ignored),
    )
