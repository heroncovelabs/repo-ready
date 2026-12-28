"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-214). ``next_version`` takes the current
version and an iterable of commit titles such as ``"feat(api)!: drop v1"``:

- A breaking change (``!`` after the type or scope) bumps MAJOR, ``feat``
  bumps MINOR, ``fix`` and ``perf`` bump PATCH; other types do not release.
- With no releasable commits (including an empty iterable) the version is
  returned unchanged.
- ``prerelease="rc"`` produces ``X.Y.Z-rc.N``. A prerelease that already
  covers the required bump keeps its core version: ``1.3.0-rc.1`` plus a fix
  becomes ``1.3.0-rc.2`` (same label) or ``1.3.0`` (no label).
- Build metadata is never carried over, and the result must have strictly
  higher SemVer precedence than the current version.

Malformed versions, labels and commit titles raise ``SemverBumpError``;
arguments of the wrong type raise ``TypeError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s](?:[^()]*[^()\s])?)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, prerelease labels or commit titles."""


class BumpLevel(IntEnum):
    """Release impact, ordered so that ``max`` picks the strongest bump."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; identifiers are stored without separators."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        identifiers = (*self.prerelease, *self.build)
        if any("." in ident for ident in identifiers) or not _VERSION_RE.fullmatch(
            str(self)
        ):
            raise SemverBumpError(f"invalid semantic version: {self!r}")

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
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (*self.core, not self.prerelease, identifiers)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed ``type(scope)!: description`` commit title."""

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
    """Outcome of ``next_version``; ``commits`` keeps the input order."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix or whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    pre, build = match.group("pre"), match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence."""
    key_a, key_b = a.precedence_key(), b.precedence_key()
    return (key_a > key_b) - (key_a < key_b)


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a single-line conventional commit title; the type is lowercased."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    stripped = title.strip()
    if "\n" in stripped or "\r" in stripped:
        raise SemverBumpError(f"commit title must be a single line: {title!r}")
    match = _TITLE_RE.fullmatch(stripped)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description").rstrip(),
    )


def _implied_level(version: Version) -> BumpLevel:
    """The bump a prerelease's core already represents over its predecessor."""
    if version.patch:
        return BumpLevel.PATCH
    if version.minor:
        return BumpLevel.MINOR
    return BumpLevel.MAJOR


def _bump_core(version: Version, level: BumpLevel) -> tuple[int, int, int]:
    if version.prerelease and level <= _implied_level(version):
        return version.core
    if level is BumpLevel.MAJOR:
        return version.major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return version.major, version.minor + 1, 0
    return version.major, version.minor, version.patch + 1


def _next_prerelease(
    version: Version, core: tuple[int, int, int], label: str
) -> tuple[str, ...]:
    *head, last = version.prerelease or ("",)
    if core == version.core and head == [label] and last.isdigit():
        return label, str(int(last) + 1)
    return label, "1"


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional commit titles."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or str, got {type(current).__name__}")
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a str, got {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    commits: list[ConventionalCommit] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, SemverBumpError) as exc:
            raise type(exc)(f"titles[{index}]: {exc}") from None

    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, tuple(commits))

    core = _bump_core(current, level)
    label = () if prerelease is None else _next_prerelease(current, core, prerelease)
    candidate = Version(*core, label)
    if compare_versions(candidate, current) <= 0:
        raise SemverBumpError(
            f"next version {candidate} would not be greater than {current}"
        )
    return BumpResult(current, candidate, level, tuple(commits))
