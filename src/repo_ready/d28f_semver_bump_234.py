"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-234). ``next_version`` takes the current
version and the titles of the commits made since it, then:

- classifies every title as a conventional commit header
  (``type(scope)!: description``): ``feat`` is a minor change, ``fix`` and
  ``perf`` are patch changes, a ``!`` marks a breaking (major) change and every
  other type releases nothing;
- applies the highest required bump to the current version;
- optionally produces a prerelease (``1.3.0-rc.1``), continuing an existing
  prerelease line (``1.3.0-rc.1`` -> ``1.3.0-rc.2``) when its base version
  already covers the required bump;
- finalises a prerelease (``1.3.0-rc.2`` -> ``1.3.0``) when no prerelease label
  is requested.

Empty commit lists, and lists without releasable commits, leave the version
unchanged. Build metadata is never carried over to a new version. Malformed
versions, titles and labels raise ``SemverBumpError`` (a ``ValueError``).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``prerelease``/``build`` hold dot-separated identifiers."""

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
        for name, pattern in (("prerelease", _PRERELEASE_ID_RE), ("build", _BUILD_ID_RE)):
            identifiers = getattr(self, name)
            if not isinstance(identifiers, tuple) or not all(
                isinstance(part, str) and pattern.fullmatch(part) for part in identifiers
            ):
                raise SemverBumpError(f"invalid {name} identifiers: {identifiers!r}")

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

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata is ignored)."""
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return (core, 1, ())
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (core, 0, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit header."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``breaking`` keeps the input order of titles."""

    previous: Version
    version: Version
    level: BumpLevel
    breaking: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.version != self.previous


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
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


def parse_commit_title(title: object) -> CommitTitle:
    """Parse a ``type(scope)!: description`` header; the type is case-insensitive."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None or match.group("description") != match.group("description").rstrip():
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _bump_core(version: Version, level: BumpLevel) -> Version:
    if level is BumpLevel.MAJOR:
        return Version(version.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def _covers(base: Version, level: BumpLevel) -> bool:
    """Whether the prerelease line of ``base`` already includes a ``level`` bump."""
    if level is BumpLevel.MAJOR:
        return base.minor == 0 and base.patch == 0
    if level is BumpLevel.MINOR:
        return base.patch == 0
    return True


def _next_prerelease(current: Version, label: str) -> tuple[str, ...]:
    if len(current.prerelease) == 2 and current.prerelease[0] == label:
        counter = current.prerelease[1]
        if counter.isdigit():
            return (label, str(int(counter) + 1))
    return (label, "1")


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version after ``current`` for the given commit titles.

    ``prerelease`` is an optional label such as ``"rc"``; the result then has
    the form ``X.Y.Z-label.N``.
    """
    previous = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    try:
        raw_titles = tuple(titles)
    except TypeError:
        raise SemverBumpError(
            f"titles must be an iterable of strings, got {type(titles).__name__}"
        ) from None


    commits = [parse_commit_title(title) for title in raw_titles]
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    breaking = tuple(title for title, commit in zip(raw_titles, commits) if commit.breaking)
    if level is BumpLevel.NONE:
        return BumpResult(previous, previous, level, breaking)

    base = Version(previous.major, previous.minor, previous.patch)
    if previous.is_prerelease and _covers(base, level):
        if prerelease is None:
            return BumpResult(previous, base, level, breaking)
        candidate = Version(
            base.major, base.minor, base.patch, _next_prerelease(previous, prerelease)
        )
        if candidate.precedence_key() <= previous.precedence_key():
            raise SemverBumpError(
                f"prerelease label {prerelease!r} would not advance past {previous}"
            )
        return BumpResult(previous, candidate, level, breaking)

    bumped = _bump_core(base, level)
    if prerelease is not None:
        bumped = Version(bumped.major, bumped.minor, bumped.patch, (prerelease, "1"))
    return BumpResult(previous, bumped, level, breaking)
