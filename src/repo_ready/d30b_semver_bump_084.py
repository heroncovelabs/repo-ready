"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-084). ``next_version`` takes the current
version and a sequence of commit titles in the ``type(scope)!: description``
form and returns a ``BumpResult``:

- A ``!`` after the type/scope marks a breaking change and bumps MAJOR.
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH; every other type
  (``docs``, ``chore``, ...) does not trigger a release.
- With no releasable commit (including an empty sequence) the version is
  returned unchanged and the bump is ``"none"``.

Prerelease handling, with ``prerelease="rc"`` for example:

- From a release, the core version is bumped and ``-rc.1`` is appended:
  ``1.2.3`` + ``feat`` -> ``1.3.0-rc.1``.
- From a prerelease, the pending release (``1.3.0`` for ``1.3.0-rc.1``)
  already covers bumps up to its own level: ``1.3.0-rc.1`` + ``fix`` ->
  ``1.3.0-rc.2``, while a breaking change moves on to ``2.0.0-rc.1``.
- Without ``prerelease`` a prerelease is finalized the same way:
  ``1.3.0-rc.2`` + ``fix`` -> ``1.3.0``.

Build metadata on the current version is ignored for precedence and dropped
from the computed version. A computed version that would not have higher
precedence than the current one (``1.0.0-beta.2`` -> ``1.0.0-alpha.1``) is
rejected. Malformed input raises ``TypeError`` for wrong types and
``SemverBumpError`` (a ``ValueError``) for bad values.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "commit_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

BumpLevel = Literal["none", "patch", "minor", "major"]

_RANK: dict[str, int] = {"none": 0, "patch": 1, "minor": 2, "major": 3}
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")

_TEXT_EDGE = r"[^\s\x00-\x1f\x7f]"
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_TEXT_EDGE}(?:[^\x00-\x1f\x7f]*{_TEXT_EDGE})?)"
)


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is invalid."""


def _check_number(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be non-negative, got {value}")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} identifiers must be strings")
        if pattern.fullmatch(value) is None:
            raise SemverBumpError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; equality is structural, see ``precedence_key``."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_number("major", self.major)
        _check_number("minor", self.minor)
        _check_number("patch", self.patch)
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

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (*self.core, 0 if self.prerelease else 1, identifiers)


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``commits`` keeps the input order."""

    current: Version
    next: Version
    bump: BumpLevel
    commits: tuple[CommitTitle, ...]


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version: {text!r}")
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
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    return CommitTitle(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def commit_bump(commit: CommitTitle) -> BumpLevel:
    """Return the bump level a single commit requires."""
    if commit.breaking:
        return "major"
    if commit.type in _MINOR_TYPES:
        return "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return "none"


def _increment(core: tuple[int, int, int], bump: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if bump == "major":
        return major + 1, 0, 0
    if bump == "minor":
        return major, minor + 1, 0
    return major, minor, patch + 1


def _pending_level(core: tuple[int, int, int]) -> BumpLevel:
    """Bump level already covered by a prerelease of ``core``."""
    _, minor, patch = core
    if patch:
        return "patch"
    if minor:
        return "minor"
    return "major"


def next_version(
    current: str | Version,
    titles: Sequence[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``titles`` committed since ``current``."""
    version = current if isinstance(current, Version) else parse_version(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Sequence):
        raise TypeError("titles must be a sequence of strings")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a string or None")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, SemverBumpError) as exc:
            raise type(exc)(f"commit #{index}: {exc}") from exc

    bump: BumpLevel = max((commit_bump(c) for c in commits), key=_RANK.__getitem__, default="none")
    if bump == "none":
        return BumpResult(version, version, bump, tuple(commits))

    if version.is_prerelease and _RANK[bump] <= _RANK[_pending_level(version.core)]:
        core = version.core
    else:
        core = _increment(version.core, bump)

    if prerelease is None:
        candidate = Version(*core)
    else:
        counter = 1
        previous = version.prerelease
        if core == version.core and len(previous) == 2 and previous[0] == prerelease and previous[1].isdigit():
            counter = int(previous[1]) + 1
        candidate = Version(*core, prerelease=(prerelease, str(counter)))

    if candidate.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"next version {candidate} would not be greater than {version}")
    return BumpResult(version, candidate, bump, tuple(commits))
