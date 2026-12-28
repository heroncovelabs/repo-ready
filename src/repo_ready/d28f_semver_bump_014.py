"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-014). ``bump_version`` takes the current
version and an iterable of commit titles such as ``feat(api)!: drop v1`` and
returns a ``BumpResult``:

- ``level``: the highest ``BumpLevel`` implied by the commits. A ``!`` after
  the type/scope marks a breaking change (``MAJOR``), ``feat`` is ``MINOR``,
  ``fix`` and ``perf`` are ``PATCH``; every other type is ``NONE``.
- ``next``: the computed version. ``NONE`` leaves the version unchanged;
  otherwise build metadata is dropped.
- ``commits``: the parsed titles, in input order.
- ``triggers``: the commits whose level equals ``level``, in input order.

Prerelease handling: when the current version is a prerelease whose core
already satisfies the bump (e.g. ``2.0.0-rc.1`` for a breaking change), the
core is released as-is instead of being bumped again. Passing ``prerelease``
(e.g. ``"rc"``) produces ``<core>-rc.1``, or increments the trailing counter
when the current version already carries that label for the same core. A
result that would not have higher precedence than the current version is
rejected.

Malformed versions, titles and labels raise ``SemverBumpError`` (a
``ValueError``); wrong argument types raise ``TypeError``.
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
    "SemverBumpError",
    "Version",
    "bump_version",
    "compare_versions",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_IDENTIFIER = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
    rf"(?:\+(?P<build>{_IDENTIFIER}(?:\.{_IDENTIFIER})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^\s()]+)\))?(?P<breaking>!)?: "
    r"(?P<description>\S(?:.*\S)?)"
)
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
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
        _check_identifiers(self.prerelease, "prerelease", numeric_strict=True)
        _check_identifiers(self.build, "build", numeric_strict=False)

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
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
    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[CommitTitle, ...]
    triggers: tuple[CommitTitle, ...]


def _check_identifiers(parts: object, field: str, *, numeric_strict: bool) -> None:
    if not isinstance(parts, tuple):
        raise TypeError(f"{field} must be a tuple of strings")
    for part in parts:
        if not isinstance(part, str):
            raise TypeError(f"{field} must be a tuple of strings")
        if re.fullmatch(_IDENTIFIER, part) is None:
            raise SemverBumpError(f"invalid {field} identifier: {part!r}")
        if numeric_strict and part.isdigit() and part != "0" and part.startswith("0"):
            raise SemverBumpError(f"{field} identifier has a leading zero: {part!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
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


def _prerelease_key(parts: tuple[str, ...]) -> tuple[tuple[int, int | str], ...]:
    # Numeric identifiers sort before alphanumeric ones and compare as ints.
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    if not isinstance(a, Version) or not isinstance(b, Version):
        raise TypeError("compare_versions expects Version instances")
    if a.core != b.core:
        return -1 if a.core < b.core else 1
    if a.prerelease == b.prerelease:
        return 0
    if not a.prerelease or not b.prerelease:
        # A release has higher precedence than any of its prereleases.
        return 1 if not a.prerelease else -1
    return -1 if _prerelease_key(a.prerelease) < _prerelease_key(b.prerelease) else 1


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; the type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"invalid conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _release_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if level is BumpLevel.MAJOR:
        satisfied = minor == 0 and patch == 0
        bumped = (major + 1, 0, 0)
    elif level is BumpLevel.MINOR:
        satisfied = patch == 0
        bumped = (major, minor + 1, 0)
    else:
        satisfied = True
        bumped = (major, minor, patch + 1)
    return current.core if current.prerelease and satisfied else bumped


def _next_prerelease(
    current: Version, core: tuple[int, int, int], label: tuple[str, ...]
) -> tuple[str, ...]:
    prerelease = current.prerelease
    if (
        core == current.core
        and len(prerelease) == len(label) + 1
        and prerelease[:-1] == label
        and prerelease[-1].isdigit()
    ):
        return label + (str(int(prerelease[-1]) + 1),)
    return label + ("1",)


def bump_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional commit titles."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or a version string")
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    label: tuple[str, ...] = ()
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a string or None")
        label = tuple(prerelease.split("."))
        _check_identifiers(label, "prerelease", numeric_strict=True)

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, SemverBumpError) as exc:
            raise type(exc)(f"commit {index}: {exc}") from None

    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, tuple(commits), ())

    core = _release_core(current, level)
    next_prerelease = _next_prerelease(current, core, label) if label else ()
    result = Version(*core, prerelease=next_prerelease)
    if compare_versions(result, current) <= 0:
        raise SemverBumpError(
            f"next version {result} does not have higher precedence than {current}"
        )
    triggers = tuple(commit for commit in commits if commit.level is level)
    return BumpResult(current, result, level, tuple(commits), triggers)
