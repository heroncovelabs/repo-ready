"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-184).

- ``parse_version`` parses a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``
  string (no ``v`` prefix, no leading zeros, no surrounding whitespace).
- ``parse_commit_title`` parses a conventional commit title
  ``type(scope)!: description``.
- ``bump_level`` reduces commit titles to the strongest required bump:
  a ``!`` marker is MAJOR, ``feat`` is MINOR, ``fix``/``perf`` are PATCH and
  every other type is NONE.
- ``next_version`` applies that bump to the current version, optionally as a
  prerelease (``1.2.0-rc.1``, then ``1.2.0-rc.2``, ...). Without a prerelease
  label a prerelease graduates to its release version. When no commit requires
  a bump the current version is returned unchanged. The result never carries
  build metadata and is always greater than the current version by SemVer
  precedence; a prerelease label that would sort lower (``rc`` -> ``beta`` on
  the same base) is rejected.

Malformed input raises ``ValueError``; values of the wrong type raise
``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "Commit",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_NUMERIC_ID_RE = re.compile(r"[0-9]+")
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
# Control characters (C0, DEL, C1) and Unicode line/paragraph separators.
_CONTROL = r"\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    # Single line, no control characters, no leading/trailing whitespace.
    rf": (?P<description>[^\s{_CONTROL}](?:[^{_CONTROL}]*[^\s{_CONTROL}])?)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class Bump(enum.IntEnum):
    """Release bump levels, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} identifiers must be strings, got {value!r}")
        if pattern.fullmatch(value) is None:
            raise ValueError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Ordering follows SemVer precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {value!r}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _precedence(self) -> tuple:
        # A release sorts after all of its prereleases; numeric identifiers
        # sort before alphanumeric ones; build metadata is ignored.
        prerelease = tuple(
            (0, int(part), "") if _NUMERIC_ID_RE.fullmatch(part) else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() < other._precedence()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() <= other._precedence()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() > other._precedence()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() >= other._precedence()


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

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
    """Parse a strict SemVer 2.0.0 string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    prerelease = match["prerelease"]
    build = match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> Commit:
    """Parse a conventional commit title such as ``feat(api)!: drop v1``."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"invalid conventional commit title: {title!r}")
    return Commit(
        type=match["type"].lower(),
        description=match["description"],
        scope=match["scope"],
        breaking=match["breaking"] is not None,
    )


def bump_level(titles: Iterable[str]) -> Bump:
    """Return the strongest bump required by ``titles`` (NONE when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    level = Bump.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except ValueError as exc:
            raise ValueError(f"commit {index}: {exc}") from None
        level = max(level, commit.bump)
    return level


def _release_target(current: Version, level: Bump) -> Version:
    """Return the release version ``level`` leads to from ``current``.

    A prerelease already points at its release, so it only moves further when
    that release is too small for the bump (``1.2.3-rc.1`` + MINOR -> 1.3.0).
    """
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        if level is Bump.MAJOR and (minor or patch):
            return Version(major + 1, 0, 0)
        if level is Bump.MINOR and patch:
            return Version(major, minor + 1, 0)
        return Version(major, minor, patch)
    if level is Bump.MAJOR:
        return Version(major + 1, 0, 0)
    if level is Bump.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _prerelease_counter(version: Version, label: str) -> int | None:
    """Return N when ``version`` is ``X.Y.Z-label.N`` (0 for ``X.Y.Z-label``)."""
    parts = version.prerelease
    if not parts or parts[0] != label:
        return None
    if len(parts) == 1:
        return 0
    if len(parts) == 2 and _NUMERIC_ID_RE.fullmatch(parts[1]):
        return int(parts[1])
    return None


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``.

    ``prerelease`` is a label such as ``"rc"``; when given the result is
    ``X.Y.Z-label.N``, incrementing N while the release target is unchanged.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a string, got {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise ValueError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is Bump.NONE:
        return current

    target = _release_target(current, level)
    if prerelease is None:
        return target

    counter = 0
    if current.is_prerelease and target == Version(current.major, current.minor, current.patch):
        counter = _prerelease_counter(current, prerelease) or 0
    result = Version(target.major, target.minor, target.patch, (prerelease, str(counter + 1)))
    if not result > current:
        raise ValueError(f"prerelease {result} would not be greater than {current}")
    return result
