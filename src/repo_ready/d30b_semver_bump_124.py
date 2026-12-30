"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-124). The public API is:

- ``Version``: a validated, immutable ``MAJOR.MINOR.PATCH[-PRE][+BUILD]``
  value. ``Version.parse`` accepts exactly the SemVer 2.0.0 grammar (no
  ``v`` prefix, no leading zeros in numeric identifiers, no empty
  identifiers, no surrounding whitespace or trailing newline).
- ``Commit`` / ``parse_commit``: a conventional commit title such as
  ``feat(api)!: drop v1 endpoints``. Unknown types are rejected.
- ``BumpLevel`` / ``bump_level``: the strongest release level implied by a
  sequence of titles. The result does not depend on the order of titles.
- ``next_version``: the version to release next, optionally as a
  prerelease (``1.3.0-rc.1``, then ``1.3.0-rc.2``, ...).
- ``sort_versions``: SemVer precedence order with a deterministic tie-break
  on build metadata.

Release rules:

- A breaking change (``!`` after the type/scope) bumps MAJOR, ``feat``
  bumps MINOR, ``fix`` and ``perf`` bump PATCH; other known types do not
  trigger a release.
- While MAJOR is 0 (initial development) a breaking change bumps MINOR.
- A prerelease already reserves its base version: ``1.3.0-rc.1`` plus a
  ``feat`` releases ``1.3.0``, while plus a breaking change it releases
  ``2.0.0``.
- When nothing triggers a release the current version is returned unchanged.
- Otherwise the result never carries build metadata and always has strictly
  higher precedence than the current version (else ``SemVerError``).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "Commit",
    "SemVerError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_ALNUM = r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*"
_PRE_IDENT = rf"(?:{_NUMERIC}|{_ALNUM})"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)
_LABEL_RE = re.compile(_ALNUM)
_COMMIT_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[A-Za-z0-9_./-]+)\))?(?P<breaking>!)?: (?P<description>\S(?:[^\r\n]*\S)?)"
)


class SemVerError(ValueError):
    """Raised for malformed versions, commit titles or arguments."""


class BumpLevel(enum.IntEnum):
    """Release level, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "build": BumpLevel.NONE,
    "chore": BumpLevel.NONE,
    "ci": BumpLevel.NONE,
    "docs": BumpLevel.NONE,
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "refactor": BumpLevel.NONE,
    "revert": BumpLevel.NONE,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise SemVerError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise SemVerError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Equality includes build metadata; use
    ``precedence_key`` (or ``sort_versions``) for SemVer precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SemVerError(f"{name} must be a non-negative int, got {value!r}")
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+sha.5``."""
        if not isinstance(text, str):
            raise SemVerError(f"version must be a string, got {type(text).__name__}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemVerError(f"invalid semantic version: {text!r}")
        pre, build = match.group("pre"), match.group("build")
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            tuple(pre.split(".")) if pre else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def core(self) -> Version:
        """The ``MAJOR.MINOR.PATCH`` part without prerelease or build."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build ignored)."""
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        idents = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in self.prerelease)
        return (self.major, self.minor, self.patch, 0, idents)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        return BumpLevel.MAJOR if self.breaking else _TYPE_LEVELS[self.type]


def parse_commit(title: str) -> Commit:
    """Parse ``type(scope)!: description``; scope and ``!`` are optional."""
    if not isinstance(title, str):
        raise SemVerError(f"commit title must be a string, got {type(title).__name__}")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise SemVerError(f"malformed conventional commit title: {title!r}")
    if match.group("type") not in _TYPE_LEVELS:
        raise SemVerError(f"unknown commit type {match.group('type')!r} in {title!r}")
    return Commit(
        type=match.group("type"),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the strongest level implied by ``titles`` (``NONE`` if empty)."""
    if isinstance(titles, (str, bytes)):
        raise SemVerError("titles must be an iterable of strings, not a single string")
    try:
        items = list(titles)
    except TypeError:
        raise SemVerError("titles must be an iterable of strings") from None
    level = BumpLevel.NONE
    for index, title in enumerate(items):
        try:
            commit = parse_commit(title)
        except SemVerError as exc:
            raise SemVerError(f"titles[{index}]: {exc}") from None
        level = max(level, commit.level)
    return level


def _release_target(current: Version, level: BumpLevel) -> Version:
    if current.major == 0 and level is BumpLevel.MAJOR:
        level = BumpLevel.MINOR
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        # The prerelease already reserves its base when that base is at least
        # as strong a bump as requested.
        reserved = (
            BumpLevel.MAJOR
            if minor == 0 and patch == 0
            else BumpLevel.MINOR
            if patch == 0
            else BumpLevel.PATCH
        )
        if current.major == 0 and reserved is BumpLevel.MAJOR:
            reserved = BumpLevel.MINOR
        if level <= reserved:
            return current.core
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _prerelease_of(target: Version, current: Version, label: str) -> Version:
    if current.core == target and current.prerelease[:1] == (label,):
        rest = current.prerelease[1:]
        if not rest:
            return Version(target.major, target.minor, target.patch, (label, "1"))
        if len(rest) == 1 and rest[0].isdigit():
            return Version(target.major, target.minor, target.patch, (label, str(int(rest[0]) + 1)))
    return Version(target.major, target.minor, target.patch, (label, "1"))


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the next version after ``current`` for the given commit titles.

    With ``prerelease`` (a single non-numeric identifier such as ``"rc"``) the
    result is ``<target>-<label>.N``, continuing the counter when ``current``
    is already a ``<label>`` prerelease of the same target.
    """
    if isinstance(current, str):
        current = Version.parse(current)
    elif not isinstance(current, Version):
        raise SemVerError(f"current must be a Version or string, got {type(current).__name__}")
    if prerelease is not None and (not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None):
        raise SemVerError(f"invalid prerelease label: {prerelease!r}")

    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return current

    target = _release_target(current, level)
    result = target if prerelease is None else _prerelease_of(target, current, prerelease)
    if result.precedence_key() <= current.precedence_key():
        raise SemVerError(f"next version {result} would not be greater than {current}")
    return result


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort by SemVer precedence; equal-precedence versions order by build."""
    if isinstance(versions, (str, bytes)):
        raise SemVerError("versions must be an iterable of versions, not a single string")
    try:
        items = list(versions)
    except TypeError:
        raise SemVerError("versions must be an iterable of versions") from None
    parsed = [v if isinstance(v, Version) else Version.parse(v) for v in items]
    return sorted(parsed, key=lambda v: (v.precedence_key(), v.build))
