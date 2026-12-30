"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-224). ``next_version`` takes the current
version and the titles of the commits made since it was released:

- ``type!: ...`` or ``type(scope)!: ...`` is a breaking change (major bump).
- ``feat`` is a minor bump; ``fix`` and ``perf`` are patch bumps.
- ``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``, ``style``
  and ``test`` do not trigger a release.

The largest bump wins, so the result does not depend on commit order. When no
commit triggers a release (including an empty list) the current version is
returned unchanged. Bumping from a prerelease first finishes that prerelease
when it already covers the bump (``1.2.0-rc.1`` + fix -> ``1.2.0``), as npm's
``semver.inc`` does. Passing ``prerelease="rc"`` produces ``<target>-rc.1``, or
increments the counter when the current version is already ``<target>-rc.N``.
Build metadata is dropped from bumped versions.

Malformed versions, unknown commit types and titles that do not follow
``type(scope)!: description`` exactly raise ``SemverBumpError``; arguments of
the wrong type raise ``TypeError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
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
# The description is a single line: no control characters or line separators,
# and no leading or trailing whitespace.
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[A-Za-z0-9._/-]+)\))?(?P<breaking>!)?"
    r": (?P<description>\S(?:[^\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]*\S)?)"
)


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is malformed."""


class Bump(IntEnum):
    """Release bump levels, ordered so that ``max`` picks the largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS: dict[str, Bump] = {
    "feat": Bump.MINOR,
    "fix": Bump.PATCH,
    "perf": Bump.PATCH,
    "build": Bump.NONE,
    "chore": Bump.NONE,
    "ci": Bump.NONE,
    "docs": Bump.NONE,
    "refactor": Bump.NONE,
    "revert": Bump.NONE,
    "style": Bump.NONE,
    "test": Bump.NONE,
}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``str()`` renders its canonical form."""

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
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple:
        """Return a sort key that orders versions by SemVer precedence.

        Build metadata is ignored, a release outranks its prereleases, and
        numeric prerelease identifiers sort numerically below alphanumeric ones.
        """
        identifiers = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident) for ident in self.prerelease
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
    def bump(self) -> Bump:
        """The release bump this commit requires on its own."""
        return Bump.MAJOR if self.breaking else _TYPE_BUMPS[self.type]


def _check_identifiers(name: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for ident in identifiers:
        if not isinstance(ident, str):
            raise TypeError(f"{name} identifiers must be strings, got {type(ident).__name__}")
        if pattern.fullmatch(ident) is None:
            raise SemverBumpError(f"invalid {name} identifier: {ident!r}")


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version: {text!r}")
    pre, build = match.group("pre"), match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description`` with a known lowercase type."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    if match.group("type") not in _TYPE_BUMPS:
        raise SemverBumpError(f"unknown commit type {match.group('type')!r} in {title!r}")
    return CommitTitle(
        type=match.group("type"),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def determine_bump(titles: Iterable[str]) -> Bump:
    """Return the largest bump required by ``titles`` (``Bump.NONE`` if empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    bump = Bump.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None
        bump = max(bump, commit.bump)
    return bump


def _release_target(current: Version, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    pending = bool(current.prerelease)
    if bump is Bump.MAJOR:
        return (major, 0, 0) if pending and minor == 0 and patch == 0 else (major + 1, 0, 0)
    if bump is Bump.MINOR:
        return (major, minor, 0) if pending and patch == 0 else (major, minor + 1, 0)
    return (major, minor, patch) if pending else (major, minor, patch + 1)


def next_version(current: Version | str, titles: Iterable[str], prerelease: str | None = None) -> Version:
    """Return the version that should follow ``current`` given commit ``titles``.

    ``prerelease`` is an optional non-numeric identifier such as ``"rc"``; the
    result is then ``<target>-<prerelease>.N``. A label that would sort below
    the current prerelease of the same target (``rc.1`` -> ``beta``) raises.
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
    target = _release_target(current, bump)
    if prerelease is None:
        return Version(*target)

    counter = 1
    same_target = (current.major, current.minor, current.patch) == target
    pre = current.prerelease
    if same_target and len(pre) == 2 and pre[0] == prerelease and pre[1].isdigit():
        counter = int(pre[1]) + 1
    result = Version(*target, prerelease=(prerelease, str(counter)))
    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"prerelease {str(result)!r} would not follow {str(current)!r}")
    return result
