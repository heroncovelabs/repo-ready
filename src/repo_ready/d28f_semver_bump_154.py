"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-154). ``next_version`` takes the current
version and an iterable of commit titles and returns a ``BumpResult``:

- Each title must be a conventional commit header ``type(scope)!: description``.
  ``feat`` is a minor bump, ``fix`` and ``perf`` are patch bumps, ``!`` marks a
  breaking change (major bump) and any other type does not trigger a release.
- The bump level is the highest level of all titles, so the result does not
  depend on title order. No releasable titles leaves the version unchanged.
- Bumping a prerelease first finalises it (``1.2.0-rc.1`` + ``fix`` ->
  ``1.2.0``), only moving further when the base version is too low for the
  level, mirroring the usual ``1.0.0-rc.1`` + breaking -> ``1.0.0`` rule.
- With ``prerelease="rc"`` the result is ``<target>-rc.1``, or the counter is
  incremented when the current version is already ``<target>-rc.N``.
- Build metadata is never carried over. Invalid input raises
  ``SemverBumpError`` (a ``ValueError``).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "SemverBumpError",
    "Version",
    "classify_title",
    "next_version",
    "parse_version",
]

_NUM = r"0|[1-9][0-9]*"
_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<pre>{_IDENT}(?:\.{_IDENT})*))?"
    rf"(?:\+(?P<build>{_IDENT}(?:\.{_IDENT})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<desc>\S.*)"
)
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")

_TYPE_LEVELS = {"feat": "MINOR", "fix": "PATCH", "perf": "PATCH"}


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class BumpLevel(enum.IntEnum):
    """Release level implied by commits, ordered from lowest to highest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def base(self) -> Version:
        """The release version without prerelease or build metadata."""
        return Version(self.major, self.minor, self.patch)


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``."""

    current: Version
    next: Version
    level: BumpLevel

    @property
    def changed(self) -> bool:
        return self.next != self.current


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semver version: {text!r}")
    prerelease = tuple(match["pre"].split(".")) if match["pre"] else ()
    for ident in prerelease:
        if ident.isdigit() and len(ident) > 1 and ident.startswith("0"):
            raise SemverBumpError(f"invalid semver version: {text!r}")
    build = tuple(match["build"].split(".")) if match["build"] else ()
    return Version(
        int(match["major"]), int(match["minor"]), int(match["patch"]), prerelease, build
    )


def classify_title(title: str) -> BumpLevel:
    """Return the bump level implied by one conventional commit title."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    if match["bang"]:
        return BumpLevel.MAJOR
    return BumpLevel[_TYPE_LEVELS.get(match["type"].lower(), "NONE")]


def next_version(
    current: str | Version,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given commit ``titles``."""
    version = _coerce_version(current)
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(
            "prerelease must be a non-numeric identifier of [0-9A-Za-z-]"
        )
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of strings")

    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            level = max(level, classify_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None

    if level is BumpLevel.NONE:
        return BumpResult(version, version, level)

    target = _release_target(version, level)
    if prerelease is None:
        return BumpResult(version, target, level)

    pre = version.prerelease
    if (
        version.base == target
        and len(pre) == 2
        and pre[0] == prerelease
        and pre[1].isdigit()
    ):
        counter = int(pre[1]) + 1
    else:
        counter = 1
    candidate = Version(target.major, target.minor, target.patch, (prerelease, str(counter)))
    if _precedence(candidate) <= _precedence(version):
        raise SemverBumpError(
            f"prerelease {prerelease!r} would not advance past {str(version)!r}"
        )
    return BumpResult(version, candidate, level)


def _coerce_version(current: object) -> Version:
    if isinstance(current, Version):
        return parse_version(str(current))
    return parse_version(current)  # type: ignore[arg-type]


def _release_target(version: Version, level: BumpLevel) -> Version:
    major, minor, patch = version.major, version.minor, version.patch
    if version.prerelease:
        # A prerelease already reserves its base release; finalise it when
        # the base is high enough for the requested level.
        if level is BumpLevel.PATCH:
            return version.base
        if level is BumpLevel.MINOR and patch == 0:
            return version.base
        if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
            return version.base
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _precedence(version: Version) -> tuple:
    """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
    release = (version.major, version.minor, version.patch)
    if not version.prerelease:
        return release, (1,)
    idents = tuple(
        (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
        for ident in version.prerelease
    )
    return release, (0, idents)
