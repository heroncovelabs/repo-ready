"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-194).

- ``parse_version`` parses a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``
  string (no ``v`` prefix, no leading zeros, no surrounding whitespace).
- ``parse_commit_title`` parses a conventional commit title such as
  ``feat(api)!: drop v1 endpoints``.
- ``determine_bump`` returns the highest bump required by a set of titles:
  a breaking change (``!``) is ``MAJOR``, ``feat`` is ``MINOR``, ``fix`` and
  ``perf`` are ``PATCH`` and every other type is ``NONE``. The result does not
  depend on the order of the titles.
- ``next_version`` applies that bump. While the major version is ``0`` a
  breaking change bumps the minor version only. When the current version is a
  prerelease whose base already covers the bump, the base is released (or the
  prerelease counter advanced) instead of bumping again. Build metadata is
  dropped from any new version.

Invalid input raises ``SemverBumpError`` (a ``ValueError``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "Bump",
    "CommitTitle",
    "SemVer",
    "SemverBumpError",
    "determine_bump",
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
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S+(?:[ \t]+\S+)*)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class Bump(IntEnum):
    """Release bump levels, ordered so that ``max`` picks the strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version; ordering follows SemVer precedence rules."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer")
        if not isinstance(self.prerelease, tuple) or not all(
            isinstance(part, str) and _PRE_IDENT_RE.fullmatch(part)
            for part in self.prerelease
        ):
            raise SemverBumpError("prerelease must be a tuple of valid identifiers")
        if not isinstance(self.build, tuple) or not all(
            isinstance(part, str) and _BUILD_IDENT_RE.fullmatch(part)
            for part in self.build
        ):
            raise SemverBumpError("build must be a tuple of valid identifiers")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _precedence(self) -> tuple:
        # A release (no prerelease) outranks any prerelease of the same core.
        # Numeric identifiers rank below alphanumeric ones and compare as ints.
        pre = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, pre)

    def __lt__(self, other: SemVer) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence() < other._precedence()


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        if self.type in _MINOR_TYPES:
            return Bump.MINOR
        if self.type in _PATCH_TYPES:
            return Bump.PATCH
        return Bump.NONE


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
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


def determine_bump(titles: Iterable[str]) -> Bump:
    """Return the strongest bump required by ``titles`` (``NONE`` if empty)."""
    if isinstance(titles, str):
        raise SemverBumpError("titles must be an iterable of strings, not a string")
    bump = Bump.NONE
    for index, title in enumerate(titles):
        try:
            parsed = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None
        bump = max(bump, parsed.bump)
    return bump


def _apply(version: SemVer, bump: Bump) -> SemVer:
    """Bump the release core of ``version``, dropping prerelease and build."""
    if bump is Bump.MAJOR:
        return SemVer(version.major + 1, 0, 0)
    if bump is Bump.MINOR:
        return SemVer(version.major, version.minor + 1, 0)
    return SemVer(version.major, version.minor, version.patch + 1)


def _covered_by(version: SemVer) -> Bump:
    """The strongest bump a prerelease's base version already represents."""
    if version.patch:
        return Bump.PATCH
    if version.minor:
        return Bump.MINOR
    return Bump.MAJOR


def next_version(
    current: str | SemVer,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> SemVer:
    """Return the version that follows ``current`` given commit ``titles``.

    If no title requires a release, ``current`` is returned unchanged. With a
    ``prerelease`` label (for example ``"rc"``) the result is a prerelease of
    the next version, numbered ``label.1``, ``label.2``, ...
    """
    version = current if isinstance(current, SemVer) else parse_version(current)
    if prerelease is not None and (
        not isinstance(prerelease, str) or not _LABEL_RE.fullmatch(prerelease)
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    bump = determine_bump(titles)
    if bump is Bump.NONE:
        return version
    if bump is Bump.MAJOR and version.major == 0:
        bump = Bump.MINOR

    core = SemVer(version.major, version.minor, version.patch)
    if version.prerelease and bump <= _covered_by(version):
        base = core
    else:
        base = _apply(core, bump)

    if prerelease is None:
        return base

    counter = 1
    if base == core and version.prerelease[:1] == (prerelease,):
        rest = version.prerelease[1:]
        if len(rest) == 1 and rest[0].isdigit():
            counter = int(rest[0]) + 1
    result = SemVer(base.major, base.minor, base.patch, (prerelease, str(counter)))
    if not version < result:
        raise SemverBumpError(
            f"prerelease {str(result)!r} would not be greater than {str(version)!r}"
        )
    return result
