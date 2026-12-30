"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The public API is:

- ``parse_version``: strict SemVer 2.0.0 parsing into a frozen ``Version``.
- ``parse_commit_title``: strict ``type(scope)!: description`` parsing into a
  frozen ``CommitTitle``.
- ``bump_level``: the highest ``BumpLevel`` required by a list of titles.
- ``next_version``: the version that should follow ``current``.

Bump rules: a ``!`` marker is a breaking change (major), ``feat`` is a minor
bump, ``fix`` and ``perf`` are patch bumps and every other type requires no
release. An empty list of titles requires no release.

Prerelease handling follows the usual "finalize before bumping" convention:
when ``current`` is a prerelease whose core already contains the required bump
(``1.2.0-rc.1`` plus a ``feat``), the core is released as is (``1.2.0``).
With a ``prerelease`` label the result is the target core plus ``label.1``,
or the next counter when ``current`` is already a prerelease of that target
with the same label (``1.2.0-rc.1`` -> ``1.2.0-rc.2``). Build metadata is
never carried over. A result that would not have higher precedence than
``current`` (e.g. switching from ``beta`` back to ``alpha``) is rejected.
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

_NUMBER = r"0|[1-9][0-9]*"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_PRERELEASE = rf"{_PRE_IDENT}(?:\.{_PRE_IDENT})*"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE}))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRERELEASE_RE = re.compile(_PRERELEASE)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>.+)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release significance, ordered so that ``max`` picks the strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``prerelease``/``build`` hold dot-separated parts."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative int, got {value!r}")
        for name, pattern in (("prerelease", _PRE_IDENT), ("build", _BUILD_IDENT)):
            parts = getattr(self, name)
            if not isinstance(parts, tuple) or not all(
                isinstance(part, str) and re.fullmatch(pattern, part) for part in parts
            ):
                raise SemverBumpError(f"invalid {name} identifiers: {parts!r}")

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

    @property
    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        # A release sorts after all of its prereleases; numeric identifiers sort
        # numerically and before alphanumeric ones, which sort lexically.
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

    @property
    def level(self) -> BumpLevel:
        """The bump this commit requires on its own."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix or whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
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
    """Parse ``type(scope)!: description``; scope and ``!`` are optional."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    description = match["description"] if match else ""
    if not description or description != description.strip() or not description.isprintable():
        raise SemverBumpError(f"invalid conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"],
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=description,
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the strongest bump required by ``titles``; every title must parse."""
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of strings, not a single string")
    return max((parse_commit_title(title).level for title in titles), default=BumpLevel.NONE)


def _release_target(current: Version, level: BumpLevel) -> Version:
    if level is BumpLevel.MAJOR:
        if current.prerelease and current.minor == 0 and current.patch == 0:
            return current.core
        return Version(current.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if current.prerelease and current.patch == 0:
            return current.core
        return Version(current.major, current.minor + 1, 0)
    if current.prerelease:
        return current.core
    return Version(current.major, current.minor, current.patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version following ``current`` for the given commit titles.

    ``current`` is returned unchanged when no title requires a release.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, not {type(current).__name__}")
    label: tuple[str, ...] = ()
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, not {type(prerelease).__name__}")
        if _PRERELEASE_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
        label = tuple(prerelease.split("."))

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    target = _release_target(current, level)
    if not label:
        return target
    counter = 1
    if current.core == target and current.prerelease[:-1] == label:
        last = current.prerelease[-1]
        if last.isdigit():
            counter = int(last) + 1
    result = Version(target.major, target.minor, target.patch, label + (str(counter),))
    if result.precedence_key <= current.precedence_key:
        raise SemverBumpError(
            f"prerelease {prerelease!r} would not advance {current} (got {result})"
        )
    return result
