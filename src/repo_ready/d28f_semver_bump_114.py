"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The bump level is derived from commit titles following
the Conventional Commits ``type(scope)!: description`` form:

- a ``!`` after the type/scope marks a breaking change -> major bump;
- ``feat`` -> minor bump;
- ``fix`` and ``perf`` -> patch bump;
- any other well-formed type (``docs``, ``chore``, ...) -> no release.

``next_version`` applies the strongest bump to the current version. When the
current version is a prerelease, a bump that its release line already covers
is not applied again (``1.3.0-rc.2`` + ``feat`` -> ``1.3.0``). Passing a
``prerelease`` label produces ``<release>-<label>.<n>``, continuing the counter
when the current version is already on that label and release line. Build
metadata is never carried over. If no commit calls for a release, the current
version is returned unchanged. The result is always checked to have strictly
higher precedence than the current version.

Malformed input raises ``SemverBumpError`` (a ``ValueError``); values of the
wrong type raise ``TypeError``. Results do not depend on commit order.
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
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_IDENT = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"^(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?\Z"
)
_PRE_IDENT_RE = re.compile(rf"^{_PRE_IDENT}\Z")
_BUILD_IDENT_RE = re.compile(rf"^{_BUILD_IDENT}\Z")
_COMMIT_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)\Z"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class Bump(IntEnum):
    """Release bump levels, ordered so that ``max`` picks the strongest."""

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
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative")
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def release(self) -> Version:
        """The version without prerelease and build parts."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build is ignored)."""
        pre = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, pre)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        if self.type in _MINOR_TYPES:
            return Bump.MINOR
        if self.type in _PATCH_TYPES:
            return Bump.PATCH
        return Bump.NONE


def _check_identifiers(name: str, parts: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(parts, tuple) or not all(isinstance(p, str) for p in parts):
        raise TypeError(f"{name} must be a tuple of str")
    for part in parts:
        if not pattern.match(part):
            raise SemverBumpError(f"invalid {name} identifier: {part!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    pre, build = match.group("pre"), match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a str")
    match = _COMMIT_RE.match(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def determine_bump(titles: Iterable[str], *, strict: bool = True) -> Bump:
    """Return the strongest bump required by ``titles``.

    With ``strict=False`` titles that are not conventional commits (merge
    commits, reverts without a type, ...) are skipped instead of raising.
    Non-string entries always raise ``TypeError``.
    """
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    bump = Bump.NONE
    for title in titles:
        try:
            commit = parse_commit_title(title)
        except SemverBumpError:
            if strict:
                raise
            continue
        bump = max(bump, commit.bump)
    return bump


def _apply_bump(current: Version, bump: Bump) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        # The prerelease already targets its release; only move past it when
        # the requested bump is larger than the one that release represents.
        if bump is Bump.MAJOR and (minor or patch):
            return Version(major + 1, 0, 0)
        if bump is Bump.MINOR and patch:
            return Version(major, minor + 1, 0)
        return current.release
    if bump is Bump.MAJOR:
        return Version(major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _parse_label(label: str) -> tuple[str, ...]:
    if not isinstance(label, str):
        raise TypeError("prerelease label must be a str")
    parts = tuple(label.split("."))
    if not label or not all(_PRE_IDENT_RE.match(part) for part in parts):
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    if parts[-1].isdigit():
        raise SemverBumpError(f"prerelease label must not end in a number: {label!r}")
    return parts


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> Version:
    """Return the version that follows ``current`` given commit ``titles``."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or str")
    label = _parse_label(prerelease) if prerelease is not None else None
    bump = determine_bump(titles, strict=strict)
    if bump is Bump.NONE:
        return current

    target = _apply_bump(current, bump)
    if label is None:
        result = target
    else:
        counter = 1
        on_same_line = current.release == target and current.prerelease[:-1] == label
        if on_same_line and current.prerelease[-1].isdigit():
            counter = int(current.prerelease[-1]) + 1
        result = Version(target.major, target.minor, target.patch, label + (str(counter),))

    if result.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"next version {result} does not follow {current}")
    return result


def sort_versions(versions: Iterable[Version | str]) -> tuple[Version, ...]:
    """Sort by SemVer precedence; ties (build metadata) break on the string form."""
    parsed = [parse_version(v) if isinstance(v, str) else v for v in versions]
    for version in parsed:
        if not isinstance(version, Version):
            raise TypeError("versions must be Version or str values")
    return tuple(sorted(parsed, key=lambda v: (v.precedence_key(), str(v))))
