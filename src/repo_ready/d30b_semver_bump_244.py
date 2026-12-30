"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-244). The public API is:

- ``parse_version`` / ``Version``: strict SemVer 2.0.0 parsing (no ``v``
  prefix, no leading zeros, no empty identifiers, no surrounding whitespace).
- ``parse_commit_title`` / ``Commit``: strict ``type(scope)!: description``
  conventional commit titles.
- ``determine_bump``: the largest ``Bump`` required by a list of titles.
  A ``!`` marker is a breaking change (major), ``feat`` is minor, ``fix``
  and ``perf`` are patch, every other type needs no release.
- ``next_version``: apply the bump to a version, optionally producing a
  prerelease such as ``1.3.0-rc.1``.
- ``sort_versions``: order versions by SemVer precedence, deterministically.

Every malformed input raises ``SemverBumpError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "Bump",
    "Commit",
    "SemverBumpError",
    "Version",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRE_IDENT = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRE_IDENT})(?:\.(?:{_PRE_IDENT}))*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[0-9A-Za-z_./-]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\x00-\x20\x7f](?:[^\x00-\x1f\x7f]*[^\x00-\x20\x7f])?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class Bump(enum.IntEnum):
    """Release impact, ordered so that ``max`` picks the strongest bump."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


PrereleaseIdent = Union[int, str]


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Numeric prerelease identifiers are ``int``."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[PrereleaseIdent, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative int, got {value!r}")
        if not isinstance(self.prerelease, tuple) or not isinstance(self.build, tuple):
            raise SemverBumpError("prerelease and build must be tuples")
        for ident in self.prerelease:
            if type(ident) is int:
                if ident < 0:
                    raise SemverBumpError(f"invalid prerelease identifier {ident!r}")
            elif not (
                isinstance(ident, str)
                and _PRE_IDENT_RE.fullmatch(ident)
                and not ident.isdigit()
            ):
                raise SemverBumpError(f"invalid prerelease identifier {ident!r}")
        for ident in self.build:
            if not (isinstance(ident, str) and _BUILD_IDENT_RE.fullmatch(ident)):
                raise SemverBumpError(f"invalid build identifier {ident!r}")

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def core(self) -> Version:
        """The ``MAJOR.MINOR.PATCH`` release without prerelease or build."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
        pre = tuple(
            (0, ident, "") if isinstance(ident, int) else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, pre)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(ident) for ident in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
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


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"malformed version {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    try:
        return Version(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            tuple(int(p) if p.isdigit() else p for p in prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )
    except SemverBumpError:
        raise
    except ValueError:
        # int() refuses numbers beyond the interpreter's digit limit.
        raise SemverBumpError(f"version number too large in {text[:40]!r}...") from None


def parse_commit_title(title: str) -> Commit:
    """Parse ``type(scope)!: description``; scope and ``!`` are optional."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed commit title {title!r}")
    return Commit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _check_iterable(name: str, value: object) -> None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise SemverBumpError(f"{name} must be an iterable, got {type(value).__name__}")


def determine_bump(titles: Iterable[str]) -> Bump:
    """Return the strongest bump required by ``titles`` (``NONE`` if empty)."""
    _check_iterable("titles", titles)
    bump = Bump.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
        bump = max(bump, commit.bump)
    return bump


def _release_target(current: Version, bump: Bump) -> Version:
    """Apply ``bump`` to ``current``; a prerelease may already satisfy it."""
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        # 1.0.0-rc.1 already carries a major bump, 1.2.0-rc.1 a minor one and
        # any prerelease a patch one: finishing it releases its core version.
        if bump is Bump.PATCH or (bump is Bump.MINOR and patch == 0) or (
            bump is Bump.MAJOR and minor == 0 and patch == 0
        ):
            return current.core
    if bump is Bump.MAJOR:
        return Version(major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``.

    With no releasable commits ``current`` is returned without build metadata.
    ``prerelease`` names a single identifier (e.g. ``"rc"``): the result is
    ``<target>-<label>.N``, where ``N`` continues an existing ``<label>.N``
    series for the same target and otherwise starts at 1.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise SemverBumpError(f"current must be a Version or str, got {type(current).__name__}")
    if prerelease is not None and not (
        isinstance(prerelease, str) and _LABEL_RE.fullmatch(prerelease)
    ):
        raise SemverBumpError(f"malformed prerelease label {prerelease!r}")

    bump = determine_bump(titles)
    if bump is Bump.NONE:
        return Version(current.major, current.minor, current.patch, current.prerelease)

    target = _release_target(current, bump)
    if prerelease is None:
        return target

    counter = 1
    if (
        target == current.core
        and len(current.prerelease) == 2
        and current.prerelease[0] == prerelease
        and isinstance(current.prerelease[1], int)
    ):
        counter = current.prerelease[1] + 1
    result = Version(target.major, target.minor, target.patch, (prerelease, counter))
    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(
            f"prerelease {result} would not be greater than current version {current}"
        )
    return result


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort by SemVer precedence; equal precedence is ordered by text."""
    _check_iterable("versions", versions)
    parsed = [v if isinstance(v, Version) else parse_version(v) for v in versions]
    return sorted(parsed, key=lambda v: (v.precedence_key(), str(v)))
