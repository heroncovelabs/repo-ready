"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-014).

- ``parse_version`` parses a strict ``MAJOR.MINOR.PATCH[-PRE][+BUILD]`` string
  (no ``v`` prefix, no leading zeros, no surrounding whitespace).
- ``parse_commit_title`` parses ``type(scope)!: description``. A ``!`` marks a
  breaking change. Unknown types are rejected.
- ``bump_level`` reduces any number of titles to the highest bump they need:
  breaking -> MAJOR, ``feat`` -> MINOR, ``fix``/``perf``/``revert`` -> PATCH,
  other known types -> NONE. The result does not depend on title order.
- ``next_version`` applies that level to a version. Releasing from a
  prerelease drops the prerelease when its core already covers the level
  (``1.2.0-rc.1`` + feat -> ``1.2.0``). With ``prerelease="rc"`` the result is
  ``<target>-rc.N``, counting up from the current ``rc.N`` on the same target.
  Build metadata is never carried over. A NONE level returns ``current``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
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

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[0-9A-Za-z][0-9A-Za-z._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or bump requests."""


class BumpLevel(enum.IntEnum):
    """Size of a version bump; higher values win when combining commits."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "revert": BumpLevel.PATCH,
    "build": BumpLevel.NONE,
    "chore": BumpLevel.NONE,
    "ci": BumpLevel.NONE,
    "docs": BumpLevel.NONE,
    "refactor": BumpLevel.NONE,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}


def _check_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SemverBumpError(f"{name} must be a non-negative integer")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise SemverBumpError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise SemverBumpError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``str()`` renders the canonical form."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_number("major", self.major)
        _check_number("minor", self.minor)
        _check_number("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def core(self) -> Version:
        """The version without prerelease and build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)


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


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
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


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description`` into a ``CommitTitle``."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None or not title.isprintable():
        raise SemverBumpError(f"malformed commit title: {title!r}")
    commit_type = match.group("type")
    if commit_type not in _TYPE_LEVELS:
        raise SemverBumpError(f"unknown commit type: {commit_type!r}")
    return CommitTitle(
        type=commit_type,
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump required by ``titles`` (NONE when empty)."""
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a string")
    level = BumpLevel.NONE
    for title in titles:
        level = max(level, parse_commit_title(title).level)
    return level


def _release_target(current: Version, level: BumpLevel) -> Version:
    pre = bool(current.prerelease)
    major, minor, patch = current.major, current.minor, current.patch
    if level is BumpLevel.MAJOR:
        if pre and minor == 0 and patch == 0:
            return current.core
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if pre and patch == 0:
            return current.core
        return Version(major, minor + 1, 0)
    if pre:
        return current.core
    return Version(major, minor, patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``.

    ``prerelease`` is an optional label such as ``"rc"``; the result is then
    ``<target>-<label>.<n>``. Raises ``SemverBumpError`` when the result would
    not have higher precedence than ``current``.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise SemverBumpError("current must be a Version or a version string")
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    target = _release_target(current, level)
    if prerelease is None:
        result = target
    else:
        counter = 1
        pre = current.prerelease
        if (
            current.core == target
            and len(pre) == 2
            and pre[0] == prerelease
            and pre[1].isdigit()
        ):
            counter = int(pre[1]) + 1
        result = Version(target.major, target.minor, target.patch, (prerelease, str(counter)))

    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"next version {result} does not follow {current}")
    return result
