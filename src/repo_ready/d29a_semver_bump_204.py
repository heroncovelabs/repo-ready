"""Compute the next SemVer 2.0.0 version from conventional commit titles.

:func:`next_version` takes a current version (``"1.2.3"``, ``"1.2.3-rc.1"`` or
a :class:`Version`) and an iterable of conventional commit titles such as
``"feat(api): add export"`` or ``"fix!: drop legacy flag"``.  The strongest
bump requested by any title wins:

- ``major``: any title with a ``!`` before the colon (breaking change)
- ``minor``: ``feat``
- ``patch``: ``fix`` or ``perf``
- none: ``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``,
  ``style``, ``test`` (no release on their own)

Prerelease handling follows the usual "graduate, then bump" rules: a
prerelease such as ``1.3.0-rc.1`` becomes ``1.3.0`` on a patch or minor bump
and ``1.0.0-rc.1`` becomes ``1.0.0`` on a breaking change.  Passing
``prerelease="rc"`` produces ``X.Y.Z-rc.N`` and increments ``N`` while the
core version does not change.

Malformed versions, titles and labels raise :class:`SemverError` subclasses
(which are also :class:`ValueError`); wrong argument types raise
:class:`TypeError`.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "InvalidVersionError",
    "MalformedCommitError",
    "SemverError",
    "Version",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]


class SemverError(ValueError):
    """Base class for invalid versions, commit titles and labels."""


class InvalidVersionError(SemverError):
    """Raised when a version string or prerelease label is not valid SemVer."""


class MalformedCommitError(SemverError):
    """Raised when a commit title is not a valid conventional commit."""


class BumpLevel(IntEnum):
    """Release strength requested by a set of commits; higher wins."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "build": BumpLevel.NONE,
    "chore": BumpLevel.NONE,
    "ci": BumpLevel.NONE,
    "docs": BumpLevel.NONE,
    "refactor": BumpLevel.NONE,
    "revert": BumpLevel.NONE,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}

_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_IDENTIFIER_RE = re.compile(_IDENTIFIER)
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
# A single prerelease label such as "rc" or "alpha"; it must not be all digits.
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_COMMIT_RE = re.compile(r"([a-z]+)(?:\(([^()\r\n]+)\))?(!)?: (\S(?:.*\S)?)")


def _require_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version.  Build metadata is not modelled."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise InvalidVersionError(f"{name} must be >= 0, got {value}")
        if not isinstance(self.prerelease, tuple):
            raise TypeError(
                f"prerelease must be a tuple of str, got {type(self.prerelease).__name__}"
            )
        for identifier in self.prerelease:
            _require_str(identifier, "prerelease identifier")
            if _IDENTIFIER_RE.fullmatch(identifier) is None:
                raise InvalidVersionError(f"invalid prerelease identifier: {identifier!r}")

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return f"{core}-{'.'.join(self.prerelease)}"
        return core


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    commit_type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        _require_str(self.commit_type, "commit_type")
        if self.commit_type not in _TYPE_LEVELS:
            raise MalformedCommitError(f"unknown commit type: {self.commit_type!r}")
        _require_str(self.description, "description")
        if _COMMIT_RE.fullmatch(f"{self.commit_type}: {self.description}") is None:
            raise MalformedCommitError(f"invalid description: {self.description!r}")
        if self.scope is not None:
            _require_str(self.scope, "scope")
            if not self.scope or re.search(r"[()\r\n]", self.scope):
                raise MalformedCommitError(f"invalid scope: {self.scope!r}")
        if not isinstance(self.breaking, bool):
            raise TypeError(f"breaking must be a bool, got {type(self.breaking).__name__}")

    @property
    def bump_level(self) -> BumpLevel:
        """Release strength this commit requests."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS[self.commit_type]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``.

    Build metadata is validated and discarded.  Leading ``v`` and surrounding
    whitespace are rejected.
    """
    _require_str(text, "version")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise InvalidVersionError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, prerelease, _build = match.groups()
    identifiers = tuple(prerelease.split(".")) if prerelease else ()
    return Version(int(major), int(minor), int(patch), identifiers)


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a conventional commit title like ``"fix(core)!: drop shim"``."""
    _require_str(title, "commit title")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise MalformedCommitError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    return ConventionalCommit(commit_type, description, scope, bang == "!")


def determine_bump(titles: Iterable[str]) -> BumpLevel:
    """Return the strongest bump requested by ``titles``.

    The result does not depend on order.  An empty iterable yields
    :attr:`BumpLevel.NONE`.  Any malformed title raises
    :class:`MalformedCommitError`.
    """
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of str, not a single str")
    level = BumpLevel.NONE
    for title in titles:
        level = max(level, parse_commit_title(title).bump_level)
    return level


def _bump_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    is_prerelease = bool(current.prerelease)
    if level is BumpLevel.MAJOR:
        if is_prerelease and minor == 0 and patch == 0:
            return major, minor, patch
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        if is_prerelease and patch == 0:
            return major, minor, patch
        return major, minor + 1, 0
    if is_prerelease:
        return major, minor, patch
    return major, minor, patch + 1


def next_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` for the given commit titles.

    With no releasable commits the current version is returned unchanged.
    When ``prerelease`` is given (for example ``"rc"``) the result carries that
    label: ``X.Y.Z-rc.1``, or ``rc.N+1`` if ``current`` already is
    ``X.Y.Z-rc.N`` and the core version does not change.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a str or Version, got {type(current).__name__}")
    if prerelease is not None:
        _require_str(prerelease, "prerelease")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise InvalidVersionError(f"invalid prerelease label: {prerelease!r}")

    level = determine_bump(titles)
    if level is BumpLevel.NONE:
        return current

    major, minor, patch = _bump_core(current, level)
    if prerelease is None:
        return Version(major, minor, patch)

    core_unchanged = (major, minor, patch) == (current.major, current.minor, current.patch)
    previous = current.prerelease
    if (
        core_unchanged
        and len(previous) == 2
        and previous[0] == prerelease
        and previous[1].isdigit()
    ):
        number = int(previous[1]) + 1
    else:
        number = 1
    return Version(major, minor, patch, (prerelease, str(number)))
