"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``next_version`` takes the current version and an
iterable of commit titles (``type(scope)!: description``) and returns a
``BumpResult`` describing the release:

- A ``!`` marker after the type/scope is a breaking change -> major bump.
- ``feat`` -> minor bump.
- ``fix`` and ``perf`` -> patch bump.
- Any other well-formed type (``docs``, ``chore``, ...) -> no release.

The highest level across all commits wins, so the result does not depend on
commit order. Build metadata of the current version is never carried over.

Prereleases follow the usual "release line" rule: when the current version is
already a prerelease of a release that satisfies the required bump (for
example ``2.0.0-rc.1`` with a breaking change), that release is reused rather
than bumped again. Passing ``prerelease="rc"`` produces ``<release>-rc.N``,
incrementing ``N`` when continuing the same prerelease line. Without it, a
prerelease graduates to its release. The computed version is guaranteed to
have strictly higher precedence than the current one; otherwise ``ValueError``
is raised.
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
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
]

_NUMERIC = r"0|[1-9][0-9]*"
_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_IDENT}(?:\.{_IDENT})*))?"
    rf"(?:\+(?P<build>{_IDENT}(?:\.{_IDENT})*))?"
)
_IDENT_RE = re.compile(_IDENT)
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s]+(?: [^()\s]+)*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S.*)"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


def _check_identifiers(field: str, identifiers: tuple[str, ...], numeric_rule: bool) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{field} must be a tuple of strings")
    for ident in identifiers:
        if not isinstance(ident, str) or not _IDENT_RE.fullmatch(ident):
            raise ValueError(f"invalid {field} identifier: {ident!r}")
        if numeric_rule and ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise ValueError(f"numeric {field} identifier has a leading zero: {ident!r}")


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int")
            if value < 0:
                raise ValueError(f"{field} must be non-negative")
        _check_identifiers("prerelease", self.prerelease, numeric_rule=True)
        _check_identifiers("build", self.build, numeric_rule=False)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
        if not isinstance(text, str):
            raise TypeError("version must be a string")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
        prerelease = match.group("prerelease")
        build = match.group("build")
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def release(self) -> Version:
        """This version without prerelease and build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


class BumpLevel(enum.IntEnum):
    """Release significance, ordered so ``max`` picks the strongest bump."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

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
    """Outcome of ``next_version``."""

    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[CommitTitle, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is normalised to lowercase."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _COMMIT_RE.fullmatch(title)
    if match is None or match.group("description") != match.group("description").rstrip():
        raise ValueError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def bump_level(commits: Iterable[CommitTitle]) -> BumpLevel:
    """Return the strongest bump required by ``commits`` (``NONE`` when empty)."""
    return max((commit.level for commit in commits), default=BumpLevel.NONE)


def _release_for(current: Version, level: BumpLevel) -> Version:
    base = current.release
    if current.is_prerelease:
        # The pending release already covers the bump: 1.2.0-rc.1 + feat -> 1.2.0.
        if level is BumpLevel.PATCH:
            return base
        if level is BumpLevel.MINOR and base.patch == 0:
            return base
        if level is BumpLevel.MAJOR and base.minor == 0 and base.patch == 0:
            return base
    if level is BumpLevel.MAJOR:
        return Version(base.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(base.major, base.minor + 1, 0)
    return Version(base.major, base.minor, base.patch + 1)


def _prerelease_for(current: Version, release: Version, label: str) -> Version:
    pre = current.prerelease
    if (
        current.release == release
        and len(pre) == 2
        and pre[0] == label
        and pre[1].isdigit()
    ):
        return Version(release.major, release.minor, release.patch, (label, str(int(pre[1]) + 1)))
    return Version(release.major, release.minor, release.patch, (label, "1"))


def _check_label(label: str) -> None:
    if not isinstance(label, str):
        raise TypeError("prerelease label must be a string")
    if not _IDENT_RE.fullmatch(label) or label.isdigit():
        raise ValueError(f"invalid prerelease label: {label!r}")


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional commit titles.

    Every title must be well formed; the first malformed one raises
    ``ValueError`` naming its position. With no releasable commits the current
    version is returned unchanged.
    """
    if isinstance(current, str):
        current = Version.parse(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or a version string")
    if prerelease is not None:
        _check_label(prerelease)
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"commit {index}: {exc}") from None

    level = bump_level(commits)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, tuple(commits))

    release = _release_for(current, level)
    target = release if prerelease is None else _prerelease_for(current, release, prerelease)
    if target.precedence_key() <= current.precedence_key():
        raise ValueError(f"next version {target} would not be greater than {current}")
    return BumpResult(current, target, level, tuple(commits))
