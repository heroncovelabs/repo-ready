"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-104).

- ``parse_version`` parses a strict SemVer 2.0.0 string (an optional leading
  ``v`` is accepted) into a frozen :class:`Version`.
- ``parse_commit_title`` parses a conventional commit title such as
  ``feat(api)!: drop v1 endpoints`` into a frozen :class:`Commit`.
- ``bump_level`` reduces commits to the strongest :class:`BumpLevel`:
  a ``!`` marker is MAJOR, ``feat`` is MINOR, ``fix``/``perf`` are PATCH and
  every other type is NONE.
- ``next_version`` applies that level to the current version. A requested
  prerelease label yields ``X.Y.Z-label.N``; repeating the same label on the
  same base increments ``N``. Without a label a prerelease graduates to its
  release. Build metadata is never carried over. NONE (including no commits)
  returns the current version unchanged.
- ``sort_versions`` orders versions by SemVer precedence, breaking ties
  between build-metadata variants by their string form so output is stable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "Commit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUM = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"v?(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<description>\S[^\r\n]*)"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(IntEnum):
    """Release impact of a change, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; identifiers are validated on construction."""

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
        _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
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

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
        if not self.prerelease:
            pre_key: tuple = (1,)
        else:
            pre_key = (
                0,
                tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease),
            )
        return (self.major, self.minor, self.patch, pre_key)


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


def _check_identifiers(name: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{name} must be a tuple of str, got {type(identifiers).__name__}")
    for identifier in identifiers:
        if not isinstance(identifier, str) or not pattern.fullmatch(identifier):
            raise SemverBumpError(f"invalid {name} identifier: {identifier!r}")


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string, optionally prefixed with ``v``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre, build = match.group("pre"), match.group("build")
    return Version(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> Commit:
    """Parse ``type(scope)!: description``; the type is normalised to lowercase."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title.strip())
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        description=match.group("description").rstrip(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("breaking") is not None,
    )


def _parse_titles(titles: Iterable[str], strict: bool) -> list[Commit]:
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of str, not a single str")
    commits: list[Commit] = []
    for title in titles:
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError:
            if strict:
                raise
    return commits


def bump_level(titles: Iterable[str], *, strict: bool = True) -> BumpLevel:
    """Return the strongest bump implied by ``titles`` (NONE when empty).

    With ``strict=False`` non-conventional titles are skipped instead of
    raising; non-string entries always raise ``TypeError``.
    """
    commits = _parse_titles(titles, strict)
    return max((commit.level for commit in commits), default=BumpLevel.NONE)


def _release_base(current: Version, level: BumpLevel) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        # A prerelease already reserves its X.Y.Z; only move past it when the
        # bump needs a stronger component than the base already provides.
        if level is BumpLevel.MAJOR and (minor or patch):
            return Version(major + 1, 0, 0)
        if level is BumpLevel.MINOR and patch:
            return Version(major, minor + 1, 0)
        return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> Version:
    """Return the version following ``current`` given the commit ``titles``."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or str, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a str, got {type(prerelease).__name__}")
        if not _LABEL_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles, strict=strict)
    if level is BumpLevel.NONE:
        return current

    base = _release_base(current, level)
    if prerelease is None:
        return base

    counter = 1
    same_base = (current.major, current.minor, current.patch) == (base.major, base.minor, base.patch)
    pre = current.prerelease
    if same_base and len(pre) == 2 and pre[0] == prerelease and pre[1].isdigit():
        counter = int(pre[1]) + 1
    return Version(base.major, base.minor, base.patch, prerelease=(prerelease, str(counter)))


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Return versions sorted ascending by SemVer precedence, deterministically."""
    if isinstance(versions, str):
        raise TypeError("versions must be an iterable, not a single str")
    parsed = [parse_version(item) if isinstance(item, str) else item for item in versions]
    for item in parsed:
        if not isinstance(item, Version):
            raise TypeError(f"expected Version or str, got {type(item).__name__}")
    return sorted(parsed, key=lambda version: (version.precedence_key(), str(version)))
