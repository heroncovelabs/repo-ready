"""Next SemVer 2.0.0 version from Conventional Commit titles (variant d30a-244).

Pure standard library. The strongest change among the titles decides the bump,
so their order never affects the result:

- a ``!`` marker (``feat!:``, ``fix(api)!:``) bumps major, also on ``0.y.z``;
- otherwise any ``feat`` bumps minor;
- otherwise any other type bumps patch;
- no titles at all leaves the current version unchanged, build metadata and
  pre-release included, even if a pre-release channel was requested.

A current pre-release already targets its ``MAJOR.MINOR.PATCH``: that core is
kept when it is large enough for the bump (``2.0.0-rc.1`` plus a breaking
change releases ``2.0.0``) and bumped otherwise. With ``prerelease="rc"`` the
result is ``CORE-rc.1``, or the next ``rc`` number when the current version is
already an ``rc`` of the same core. A result that would not have higher
precedence than the current version (``rc`` back to ``alpha``) is an error.

Build metadata is dropped from a bumped version. All invalid input raises
:class:`SemverBumpError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "MAX_VERSION_LENGTH",
    "Bump",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

MAX_VERSION_LENGTH = 256

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\s](?:[^()]*[^()\s])?)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)


class SemverBumpError(ValueError):
    """Raised for any invalid version, commit title or option."""


class Bump(IntEnum):
    """Size of a version change, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version; ``str()`` gives its canonical text."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for number in (self.major, self.minor, self.patch):
            # The upper bound keeps str() within Python's integer digit limit.
            if type(number) is not int or not 0 <= number < 10**MAX_VERSION_LENGTH:
                raise SemverBumpError("version numbers must be non-negative integers of bounded size")
        for identifiers, pattern in ((self.prerelease, _PRE_ID), (self.build, _BUILD_ID)):
            if not isinstance(identifiers, tuple) or not all(
                isinstance(item, str) and re.fullmatch(pattern, item) for item in identifiers
            ):
                raise SemverBumpError(f"invalid version identifiers: {identifiers!r}")
        if len(str(self)) > MAX_VERSION_LENGTH:
            raise SemverBumpError(f"version is longer than {MAX_VERSION_LENGTH} characters")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple:
        """Return a sort key following SemVer precedence (build is ignored)."""
        identifiers = tuple(
            (0, int(item), "") if item.isdigit() else (1, 0, item) for item in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """One parsed ``type(scope)!: description`` title; ``type`` is lower-cased."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        return Bump.MINOR if self.type == "feat" else Bump.PATCH


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str) or len(text) > MAX_VERSION_LENGTH:
        raise SemverBumpError(f"version must be a string of at most {MAX_VERSION_LENGTH} characters")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    prerelease, build = match["prerelease"], match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse one single-line Conventional Commit title.

    ``BREAKING-CHANGE`` is a footer token, not a type, so it is rejected rather
    than being counted as a patch.
    """
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    if any(unicodedata.category(char) in ("Cc", "Cs", "Zl", "Zp") for char in title):
        raise SemverBumpError(f"commit title contains control characters: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None or match["type"].upper() == "BREAKING-CHANGE":
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        description=match["description"],
        scope=match["scope"],
        breaking=match["bang"] is not None,
    )


def determine_bump(titles: Sequence[str]) -> Bump:
    """Return the strongest bump among ``titles`` (``Bump.NONE`` if empty).

    Every title is validated, including those after a breaking change.
    """
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Sequence):
        raise SemverBumpError("titles must be a sequence of strings")
    bumps = [parse_commit_title(title).bump for title in titles]
    return max(bumps, default=Bump.NONE)


def next_version(current: str, titles: Sequence[str], *, prerelease: str | None = None) -> str:
    """Return the version following ``current`` for the given commit ``titles``.

    ``prerelease`` is an optional channel of dot-separated pre-release
    identifiers, such as ``"rc"``. See the module docstring for the rules.
    """
    version = parse_version(current)
    channel = None if prerelease is None else _parse_channel(prerelease)
    bump = determine_bump(titles)
    if bump is Bump.NONE:
        return str(version)

    core = _next_core(version, bump)
    if channel is None:
        return str(Version(*core))

    number = 1
    size = len(channel)
    if core == (version.major, version.minor, version.patch) and version.prerelease[:size] == channel:
        rest = version.prerelease[size:]
        if rest and rest[0].isdigit():
            number = int(rest[0]) + 1
    result = Version(*core, prerelease=(*channel, str(number)))
    if result.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"pre-release {result} would not be newer than {version}")
    return str(result)


def _parse_channel(channel: str) -> tuple[str, ...]:
    if not isinstance(channel, str) or not re.fullmatch(rf"{_PRE_ID}(?:\.{_PRE_ID})*", channel):
        raise SemverBumpError(f"invalid pre-release channel: {channel!r}")
    return tuple(channel.split("."))


def _next_core(version: Version, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = version.major, version.minor, version.patch
    pending = bool(version.prerelease)
    if bump is Bump.MAJOR:
        return (major, 0, 0) if pending and minor == 0 and patch == 0 else (major + 1, 0, 0)
    if bump is Bump.MINOR:
        return (major, minor, 0) if pending and patch == 0 else (major, minor + 1, 0)
    return (major, minor, patch) if pending else (major, minor, patch + 1)
