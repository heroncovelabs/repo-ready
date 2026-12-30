"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-184).

- ``parse_version`` strictly parses ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``
  (no ``v`` prefix, no leading zeros, no empty identifiers, no whitespace).
- ``parse_commit_title`` strictly parses ``type(scope)!: description``.
- ``determine_bump`` reduces commit titles to the largest required bump:
  a ``!`` marker is MAJOR, ``feat`` is MINOR, ``fix``/``perf`` are PATCH and
  any other type is NONE.
- ``next_version`` applies that bump. A prerelease base that already covers
  the bump is released as-is (``1.2.0-rc.1`` + ``feat`` -> ``1.2.0``). With a
  ``prerelease`` label the result is a prerelease instead, and a matching
  label is incremented (``1.2.0-rc.1`` -> ``1.2.0-rc.2``). Build metadata is
  dropped whenever the version changes. The result must have strictly higher
  precedence than the current version, otherwise ``SemverBumpError`` is
  raised.
- ``sort_versions`` orders versions by SemVer precedence, breaking ties on
  build metadata by the version string so the order is deterministic.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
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
# Description: printable text without control characters, line separators or
# surrounding spaces.
_CONTROL = r"\x00-\x1f\x7f-\x9f" "\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[0-9A-Za-z_./-]+)\))?(?P<breaking>!)?: "
    rf"(?P<description>[^ {_CONTROL}](?:[^{_CONTROL}]*[^ {_CONTROL}])?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class Bump(enum.IntEnum):
    """Size of a version bump; larger values win when combining commits."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; compare with ``precedence_key``."""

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
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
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
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        if self.type in _MINOR_TYPES:
            return Bump.MINOR
        if self.type in _PATCH_TYPES:
            return Bump.PATCH
        return Bump.NONE


def _check_identifiers(name: str, parts: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(parts, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for part in parts:
        if not isinstance(part, str):
            raise TypeError(f"{name} identifiers must be strings")
        if pattern.fullmatch(part) is None:
            raise SemverBumpError(f"invalid {name} identifier: {part!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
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
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def determine_bump(titles: Iterable[str]) -> Bump:
    """Return the largest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    return max((parse_commit_title(title).bump for title in titles), default=Bump.NONE)


def _release_core(current: Version, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    if current.prerelease:
        # The prerelease already targets its core; reuse it if it covers the bump.
        if bump is Bump.MAJOR and minor == 0 and patch == 0:
            return major, minor, patch
        if bump is Bump.MINOR and patch == 0:
            return major, minor, patch
        if bump is Bump.PATCH:
            return major, minor, patch
    if bump is Bump.MAJOR:
        return major + 1, 0, 0
    if bump is Bump.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``.

    ``current`` is returned unchanged when no title requires a bump.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, got {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    bump = determine_bump(titles)
    if bump is Bump.NONE:
        return current

    core = _release_core(current, bump)
    if prerelease is None:
        result = Version(*core)
    elif (
        core == (current.major, current.minor, current.patch)
        and len(current.prerelease) == 2
        and current.prerelease[0] == prerelease
        and current.prerelease[1].isdigit()
    ):
        result = Version(*core, (prerelease, str(int(current.prerelease[1]) + 1)))
    else:
        result = Version(*core, (prerelease, "1"))

    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"next version {result} does not follow {current}")
    return result


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Return ``versions`` parsed and sorted ascending by SemVer precedence."""
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable, not a single string")
    parsed = [v if isinstance(v, Version) else parse_version(v) for v in versions]
    return sorted(parsed, key=lambda v: (v.precedence_key(), str(v)))
