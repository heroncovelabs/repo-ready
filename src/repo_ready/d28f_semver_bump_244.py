"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. ``bump_version`` takes the current version and an
iterable of commit titles (``type(scope)!: subject``) and returns a
``BumpResult`` describing the next version:

- ``feat`` bumps MINOR, ``fix`` and ``perf`` bump PATCH, a ``!`` after the
  type/scope marks a breaking change and bumps MAJOR. Other types (``docs``,
  ``chore``, ...) do not trigger a release.
- The bump level is the maximum over all commits, so the result does not
  depend on commit order.
- With ``prerelease="rc"`` the next version is a prerelease (``X.Y.Z-rc.N``);
  repeated prereleases for the same target increment ``N``.
- Releasing from a prerelease drops the prerelease suffix when the pending
  version already covers the required bump (``1.2.0-rc.3`` + ``fix`` ->
  ``1.2.0``), otherwise bumps past it (``1.2.1-rc.1`` + ``feat`` -> ``1.3.0``).
- Build metadata is validated on input and never carried to the next version.

Malformed titles raise ``SemVerError`` by default; with ``strict=False`` they
are skipped and reported in ``BumpResult.skipped`` in input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "SemVerError",
    "Version",
    "bump_version",
    "compare_versions",
    "parse_commit_title",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemVerError(ValueError):
    """Raised for malformed versions, commit titles or bump options."""


class BumpLevel(IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Equality is structural (includes build)."""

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
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise TypeError(f"version must be a str, got {type(text).__name__}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemVerError(f"not a SemVer 2.0.0 version: {text!r}")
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

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease)
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit header."""

    type: str
    scope: str | None
    breaking: bool
    subject: str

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
    """Outcome of ``bump_version``."""

    current: Version
    next_version: Version
    level: BumpLevel
    commits: tuple[CommitTitle, ...]
    skipped: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.next_version != self.current


def _check_identifiers(name: str, parts: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(parts, tuple):
        raise TypeError(f"{name} must be a tuple of str, got {type(parts).__name__}")
    for part in parts:
        if not isinstance(part, str) or pattern.fullmatch(part) is None:
            raise SemVerError(f"invalid {name} identifier: {part!r}")


def compare_versions(left: Version, right: Version) -> int:
    """Return -1, 0 or 1 comparing ``left`` and ``right`` by SemVer precedence."""
    left_key, right_key = left.precedence_key(), right.precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: subject``; the type is normalised to lower case."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title.strip())
    if match is None:
        raise SemVerError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=match.group("breaking") is not None,
        subject=match.group("subject").strip(),
    )


def _pending_level(version: Version) -> BumpLevel:
    """The bump a prerelease of ``version`` already represents."""
    if version.minor == 0 and version.patch == 0:
        return BumpLevel.MAJOR
    if version.patch == 0:
        return BumpLevel.MINOR
    return BumpLevel.PATCH


def _increment(major: int, minor: int, patch: int, level: BumpLevel) -> tuple[int, int, int]:
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def _release_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    core = (current.major, current.minor, current.patch)
    if current.is_prerelease and level <= _pending_level(current):
        return core
    return _increment(*core, level)


def _next_prerelease(current: Version, core: tuple[int, int, int], label: str) -> tuple[str, ...]:
    same_core = (current.major, current.minor, current.patch) == core
    parts = current.prerelease
    if same_core and len(parts) == 2 and parts[0] == label and parts[1].isdigit():
        return (label, str(int(parts[1]) + 1))
    return (label, "1")


def bump_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional commit ``titles``."""
    if isinstance(current, str):
        current = Version.parse(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a str or Version, got {type(current).__name__}")
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str")
    if prerelease is not None and (not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None):
        raise SemVerError(f"prerelease label must be a non-numeric identifier, got {prerelease!r}")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    commits: list[CommitTitle] = []
    skipped: list[str] = []
    for title in titles:
        try:
            commits.append(parse_commit_title(title))
        except (SemVerError, TypeError):
            if strict:
                raise
            skipped.append(title if isinstance(title, str) else repr(title))

    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, tuple(commits), tuple(skipped))

    core = _release_core(current, level)
    identifiers = _next_prerelease(current, core, prerelease) if prerelease is not None else ()
    candidate = Version(*core, identifiers)
    if compare_versions(candidate, current) <= 0:
        raise SemVerError(f"next version {candidate} would not be greater than {current}")
    return BumpResult(current, candidate, level, tuple(commits), tuple(skipped))
