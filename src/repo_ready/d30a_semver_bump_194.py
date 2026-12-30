"""Next SemVer 2.0.0 version from Conventional Commit titles (variant d30a-194).

Pure standard library. Titles have the form ``type(scope)!: description``.
A ``!`` marker is a major bump (also from ``0.y.z``), ``feat`` a minor bump,
``fix`` and ``perf`` a patch bump, and every other type releases nothing.
Commit types are case-insensitive.

Rules applied by :func:`compute_next_version`:

- With nothing releasable (including no titles) the current version is
  returned exactly as given, even if a prerelease label was requested.
- A final version is bumped at the required level. A prerelease already
  targets its ``MAJOR.MINOR.PATCH``, so that core is kept when it is high
  enough for the level (``2.0.0-rc.1`` covers any change, ``1.2.3-rc.1`` only
  a patch) and bumped otherwise.
- Without a prerelease label the result is a final version. With one, the
  result is ``core-label.0``, or ``core-label.N+1`` when the current version is
  ``core-label.N``. A label that would not raise the precedence is an error.
- Build metadata is dropped from a new version.

All invalid input raises :class:`SemverBumpError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "MAX_VERSION_LENGTH",
    "BumpLevel",
    "BumpResult",
    "Commit",
    "SemverBumpError",
    "Version",
    "compute_next_version",
    "parse_commit_title",
    "parse_version",
]

MAX_VERSION_LENGTH = 256

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_TYPE = r"[A-Za-z][A-Za-z0-9_-]*"
_TYPE_RE = re.compile(_TYPE)
_TITLE_RE = re.compile(
    rf"(?P<type>{_TYPE})(?:\((?P<scope>[^()]*)\))?(?P<bang>!)?: (?P<description>.+)"
)


class SemverBumpError(ValueError):
    """Raised for any invalid version, commit title or prerelease label."""


class BumpLevel(IntEnum):
    """Size of a release, ordered from smallest to largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version of at most ``MAX_VERSION_LENGTH`` characters."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for number in (self.major, self.minor, self.patch):
            if type(number) is not int or not 0 <= number < 10**MAX_VERSION_LENGTH:
                raise SemverBumpError("version numbers must be non-negative integers in range")
        for identifiers, pattern in ((self.prerelease, _PRE_ID_RE), (self.build, _BUILD_ID_RE)):
            if not isinstance(identifiers, tuple) or not all(
                isinstance(item, str) and pattern.fullmatch(item) for item in identifiers
            ):
                raise SemverBumpError("invalid prerelease or build identifiers")
        if len(str(self)) > MAX_VERSION_LENGTH:
            raise SemverBumpError(f"version exceeds {MAX_VERSION_LENGTH} characters")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
    """One validated Conventional Commit title; ``type`` is stored lower-case."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not _TYPE_RE.fullmatch(self.type):
            raise SemverBumpError(f"invalid commit type: {self.type!r}")
        # A footer token is not a title type; ignoring it would hide a breaking change.
        if self.type.lower() == "breaking-change":
            raise SemverBumpError("mark a breaking change with '!', not a footer token")
        _check_text("description", self.description)
        if self.scope is not None:
            _check_text("scope", self.scope)
            if "(" in self.scope or ")" in self.scope:
                raise SemverBumpError(f"invalid commit scope: {self.scope!r}")
        if not isinstance(self.breaking, bool):
            raise SemverBumpError("breaking must be a bool")
        object.__setattr__(self, "type", self.type.lower())

    @property
    def level(self) -> BumpLevel:
        """Return the bump this commit requires."""
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type == "feat":
            return BumpLevel.MINOR
        if self.type in ("fix", "perf"):
            return BumpLevel.PATCH
        return BumpLevel.NONE


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`compute_next_version`; ``commits`` keep the input order."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[Commit, ...]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str) or len(text) > MAX_VERSION_LENGTH:
        raise SemverBumpError(f"version must be a string of at most {MAX_VERSION_LENGTH} characters")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    prerelease, build = match.group("prerelease", "build")
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> Commit:
    """Parse one single-line ``type(scope)!: description`` title."""
    match = _TITLE_RE.fullmatch(title) if isinstance(title, str) else None
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return Commit(
        type=match["type"],
        description=match["description"],
        scope=match["scope"],
        breaking=match["bang"] is not None,
    )


def compute_next_version(
    current: str, titles: Iterable[str], prerelease: str | None = None
) -> BumpResult:
    """Return the version following ``current`` for the commit ``titles``.

    ``prerelease`` is a label such as ``"rc"`` or ``"alpha"``; see the module
    docstring for the rules. Every title and the label are validated, whether
    or not they affect the result.
    """
    version = parse_version(current)
    label = _parse_label(prerelease)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of strings, not a single value")
    commits = tuple(parse_commit_title(title) for title in titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(version, version, level, commits)
    return BumpResult(version, _next(version, level, label), level, commits)


def _check_text(name: str, value: object) -> None:
    """Require a non-blank, trimmed, single-line string without control characters."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(unicodedata.category(char) in ("Cc", "Cs", "Zl", "Zp") for char in value)
    ):
        raise SemverBumpError(f"invalid commit {name}: {value!r}")


def _parse_label(label: object) -> tuple[str, ...]:
    if label is None:
        return ()
    if isinstance(label, str):
        identifiers = tuple(label.split("."))
        if all(_PRE_ID_RE.fullmatch(item) for item in identifiers):
            return identifiers
    raise SemverBumpError(f"invalid prerelease label: {label!r}")


def _next(current: Version, level: BumpLevel, label: tuple[str, ...]) -> Version:
    core = (current.major, current.minor, current.patch)
    covered = bool(current.prerelease) and (
        level is BumpLevel.PATCH
        or (level is BumpLevel.MINOR and current.patch == 0)
        or (level is BumpLevel.MAJOR and current.minor == 0 and current.patch == 0)
    )
    if not covered:
        if level is BumpLevel.MAJOR:
            core = (current.major + 1, 0, 0)
        elif level is BumpLevel.MINOR:
            core = (current.major, current.minor + 1, 0)
        else:
            core = (current.major, current.minor, current.patch + 1)
    if not label:
        return Version(*core)

    counter = 0
    previous = current.prerelease
    if covered and previous[:-1] == label and previous[-1].isdigit():
        counter = int(previous[-1]) + 1
    result = Version(*core, prerelease=(*label, str(counter)))
    if _precedence(result) <= _precedence(current):
        raise SemverBumpError(f"prerelease {result} would not be newer than {current}")
    return result


def _precedence(version: Version) -> tuple:
    """Return the SemVer precedence key (build metadata is ignored)."""
    identifiers = tuple(
        (0, int(item), "") if item.isdigit() else (1, 0, item) for item in version.prerelease
    )
    return (version.major, version.minor, version.patch, not version.prerelease, identifiers)
