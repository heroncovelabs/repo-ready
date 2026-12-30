"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns a
``BumpResult`` describing the required bump and the next version:

- a breaking change (``!`` after the type/scope) bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- every other known type requires no release.

The bump is the highest level demanded by any commit, so the result does not
depend on commit order. When the current version is a prerelease whose core
already covers the bump (for example ``2.0.0-rc.1`` and a breaking change),
the core is kept: without a ``prerelease`` label the release ``2.0.0`` is
produced, with a label the prerelease counter advances (``2.0.0-rc.2``).
Build metadata is never carried over. Malformed versions, titles and labels
raise ``SemverBumpError``.
"""

from __future__ import annotations

import enum
import functools
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "COMMIT_TYPES",
    "Bump",
    "BumpResult",
    "Commit",
    "SemverBumpError",
    "Version",
    "next_version",
    "parse_commit",
]

COMMIT_TYPES = frozenset(
    {"build", "chore", "ci", "docs", "feat", "fix", "perf", "refactor", "revert", "style", "test"}
)

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>(?:{_PRERELEASE_ID})(?:\.(?:{_PRERELEASE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_COMMIT_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\s](?:[^\r\n]*[^\s])?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class Bump(enum.IntEnum):
    """Release level demanded by a commit, ordered by significance."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@functools.total_ordering
@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; equality and ordering follow SemVer precedence.

    As the specification requires, build metadata is ignored when comparing.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"malformed version: {text!r}")
        prerelease, build = match["prerelease"], match["build"]
        return cls(
            int(match["major"]),
            int(match["minor"]),
            int(match["patch"]),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.core)
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _precedence(self) -> tuple:
        # A release outranks any prerelease of the same core; numeric
        # identifiers rank below alphanumeric ones; build metadata is ignored.
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return self.core, not self.prerelease, identifiers

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() == other._precedence()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() < other._precedence()

    def __hash__(self) -> int:
        return hash(self._precedence())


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
        if self.type == "feat":
            return Bump.MINOR
        if self.type in ("fix", "perf"):
            return Bump.PATCH
        return Bump.NONE


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``next`` equals ``current`` when no release is due."""

    current: Version
    next: Version
    bump: Bump
    commits: tuple[Commit, ...]


def parse_commit(title: str) -> Commit:
    """Parse a single-line conventional commit title such as ``feat(api)!: drop v1``."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _COMMIT_RE.fullmatch(title)
    if match is None or not title.isprintable():
        raise SemverBumpError(f"malformed commit title: {title!r}")
    if match["type"] not in COMMIT_TYPES:
        raise SemverBumpError(f"unknown commit type {match['type']!r} in {title!r}")
    return Commit(match["type"], match["scope"], match["breaking"] is not None, match["description"])


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version after applying ``titles`` to ``current``.

    ``prerelease`` is an optional label such as ``"rc"``; when given, the next
    version is ``<core>-<label>.<n>``.
    """
    version = current if isinstance(current, Version) else Version.parse(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError(f"titles must be an iterable of strings, got {type(titles).__name__}")
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"malformed prerelease label: {prerelease!r}")

    commits = tuple(parse_commit(title) for title in titles)
    bump = max((commit.bump for commit in commits), default=Bump.NONE)
    if bump is Bump.NONE:
        return BumpResult(version, version, bump, commits)

    keep_core = version.is_prerelease and _core_covers(version, bump)
    core = version.core if keep_core else _bump_core(version.core, bump)
    if prerelease is None:
        candidate = Version(*core)
    elif keep_core and version.prerelease[:-1] == (prerelease,) and version.prerelease[-1].isdigit():
        candidate = Version(*core, (prerelease, str(int(version.prerelease[-1]) + 1)))
    else:
        candidate = Version(*core, (prerelease, "0"))
    if candidate <= version:
        raise SemverBumpError(f"next version {candidate} would not be greater than {version}")
    return BumpResult(version, candidate, bump, commits)


def _check_identifiers(name: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise SemverBumpError(f"{name} must be a tuple of strings")
    for part in identifiers:
        if not isinstance(part, str) or pattern.fullmatch(part) is None:
            raise SemverBumpError(f"malformed {name} identifier: {part!r}")


def _core_covers(version: Version, bump: Bump) -> bool:
    """Whether the prerelease core already includes a bump of this level."""
    if bump is Bump.MAJOR:
        return version.minor == 0 and version.patch == 0
    if bump is Bump.MINOR:
        return version.patch == 0
    return True


def _bump_core(core: tuple[int, int, int], bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = core
    if bump is Bump.MAJOR:
        return major + 1, 0, 0
    if bump is Bump.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1
