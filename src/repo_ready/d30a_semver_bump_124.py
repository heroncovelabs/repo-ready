"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Pure standard library (variant d30a-124). :func:`semver_bump` takes the current
version and a list or tuple of commit titles of the form
``type(scope)!: description`` and applies the highest bump any title asks for:

- ``!`` before the colon (a breaking change): major, also for ``0.y.z``.
- ``feat``: minor.
- any other type: patch.
- no titles: the current version is returned unchanged.

Pre-releases:

- A stable target from a pre-release promotes it when its core already covers
  the bump (``2.0.0-rc.1`` plus a breaking change gives ``2.0.0``); otherwise
  the core is bumped (``1.2.3-rc.1`` plus ``feat`` gives ``1.3.0``).
- With ``prerelease="rc"`` the same core is computed and suffixed ``-rc.1``,
  or the trailing number is incremented (``-rc.1`` to ``-rc.2``). A result
  that would not rank above the current version is an error.

Build metadata is dropped from a bumped version. All validation is fail-closed
and raises :class:`SemverBumpError`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = [
    "MAX_VERSION_LENGTH",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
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
_LEVELS = ("none", "patch", "minor", "major")


class SemverBumpError(ValueError):
    """Raised for any invalid version, commit title or option."""


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for number in (self.major, self.minor, self.patch):
            # The bit limit keeps str() below the interpreter's digit limit.
            if type(number) is not int or number < 0 or number.bit_length() > MAX_VERSION_LENGTH * 4:
                raise SemverBumpError("version numbers must be non-negative integers of bounded size")
        for identifiers, pattern in ((self.prerelease, _PRE_ID), (self.build, _BUILD_ID)):
            if not isinstance(identifiers, tuple) or not all(
                isinstance(item, str) and re.fullmatch(pattern, item) for item in identifiers
            ):
                raise SemverBumpError(f"invalid pre-release or build identifiers: {identifiers!r}")
        if len(str(self)) > MAX_VERSION_LENGTH:
            raise SemverBumpError(f"version is longer than {MAX_VERSION_LENGTH} characters")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """One parsed commit title; ``type`` is lower-cased."""

    type: str
    scope: str | None
    description: str
    breaking: bool

    @property
    def level(self) -> str:
        """The bump this commit asks for: ``major``, ``minor`` or ``patch``."""
        if self.breaking:
            return "major"
        return "minor" if self.type == "feat" else "patch"


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`semver_bump`; ``commits`` keeps the input order."""

    current: Version
    next: Version
    level: str
    commits: tuple[CommitTitle, ...]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix or whitespace)."""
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
    """Parse one single-line ``type(scope)!: description`` commit title."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    # Control characters and Unicode line or paragraph separators.
    if any(unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in title):
        raise SemverBumpError(f"commit title contains control characters: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        description=match["description"],
        breaking=match["bang"] is not None,
    )


def semver_bump(
    current: str,
    titles: list[str] | tuple[str, ...],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the version that follows ``current`` given the commit ``titles``.

    ``prerelease`` is a dot-separated SemVer pre-release label such as ``"rc"``,
    or ``None`` for a stable release.
    """
    version = parse_version(current)
    # Only ordered containers, so that ``commits`` is deterministic.
    if not isinstance(titles, (list, tuple)):
        raise SemverBumpError("titles must be a list or tuple of strings")
    label: tuple[str, ...] = ()
    if prerelease is not None:
        if not isinstance(prerelease, str) or not re.fullmatch(rf"{_PRE_ID}(?:\.{_PRE_ID})*", prerelease):
            raise SemverBumpError(f"invalid pre-release label: {prerelease!r}")
        label = tuple(prerelease.split("."))

    commits = tuple(parse_commit_title(title) for title in titles)
    level = max((commit.level for commit in commits), key=_LEVELS.index, default="none")
    if level == "none":
        return BumpResult(version, version, level, commits)

    major, minor, patch = _next_core(version, level)
    if not label:
        return BumpResult(version, Version(major, minor, patch), level, commits)

    same_core = (major, minor, patch) == (version.major, version.minor, version.patch)
    old = version.prerelease
    number = 1
    if same_core and old[:-1] == label and old[-1].isdigit():
        number = int(old[-1]) + 1
    suffix = (*label, str(number))
    # On a new core the version always ranks higher; on the same core the suffix must.
    if same_core and _rank(suffix) <= _rank(old):
        raise SemverBumpError(f"pre-release {prerelease!r} would not rank above {current!r}")
    return BumpResult(version, Version(major, minor, patch, suffix), level, commits)


def _next_core(version: Version, level: str) -> tuple[int, int, int]:
    major, minor, patch = version.major, version.minor, version.patch
    pre = bool(version.prerelease)
    if level == "major":
        return (major, 0, 0) if pre and minor == 0 and patch == 0 else (major + 1, 0, 0)
    if level == "minor":
        return (major, minor, 0) if pre and patch == 0 else (major, minor + 1, 0)
    return (major, minor, patch) if pre else (major, minor, patch + 1)


def _rank(prerelease: tuple[str, ...]) -> tuple[tuple[int, int, str], ...]:
    """Sort key for SemVer precedence: numeric identifiers rank below others."""
    return tuple((0, int(item), "") if item.isdigit() else (1, 0, item) for item in prerelease)
