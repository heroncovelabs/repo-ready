"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Variant d30a-234. Pure standard library.

``next_version`` takes the current version and the conventional commit titles
made since it, and returns a ``BumpResult``:

- ``feat`` bumps MINOR, ``fix`` and ``perf`` bump PATCH, any type marked with
  ``!`` (``feat!: ...``, ``fix(api)!: ...``) bumps MAJOR. Other types
  (``docs``, ``chore``, ...) do not trigger a release. The highest level wins,
  so the result does not depend on commit order.
- With no releasable commits the version is returned unchanged.
- With a ``prerelease`` label (e.g. ``"rc"``) the result is ``X.Y.Z-label.N``.
  When the current version is already a prerelease whose core covers the
  required bump (``2.0.0-*`` covers MAJOR, ``1.3.0-*`` MINOR, ``1.2.4-*``
  PATCH), the core is kept and the counter advances (``rc.1`` -> ``rc.2``, or
  restarts at ``1`` for a new label). Otherwise the core is bumped.
- Without a label a covering prerelease is finalised (``1.3.0-rc.2`` ->
  ``1.3.0``); otherwise the core is bumped.
- Build metadata is never carried over, and the result must have higher
  precedence than the current version (a label sorting below the current one,
  such as ``beta`` after ``rc``, is refused).

Malformed versions, titles and labels raise ``SemverBumpError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_ID = rf"{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_ID = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>(?:{_PRE_ID})(?:\.(?:{_PRE_ID}))*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_NUMERIC_RE = re.compile(_NUMERIC)
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?: "
    r"(?P<description>[^\x00-\x20\x7f](?:[^\x00-\x1f\x7f]*[^\x00-\x20\x7f])?)"
)


class SemverBumpError(ValueError):
    """Raised for a malformed version, commit title or prerelease label."""


class BumpLevel(IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _check_identifiers(field: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise SemverBumpError(f"{field} must be a tuple of strings")
    for identifier in identifiers:
        if not isinstance(identifier, str) or pattern.fullmatch(identifier) is None:
            raise SemverBumpError(f"invalid {field} identifier: {identifier!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``prerelease`` and ``build`` hold dot-separated parts."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{field} must be a non-negative integer")
        _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.core)
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title such as ``feat(cli)!: drop flag``."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


@dataclass(frozen=True)
class BumpResult:
    current: Version
    next: Version
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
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


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse ``type(scope)!: description``; the type is normalised to lowercase."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _precedence_key(version: Version) -> tuple:
    identifiers = tuple(
        (0, int(part), "") if _NUMERIC_RE.fullmatch(part) else (1, 0, part)
        for part in version.prerelease
    )
    return (*version.core, not version.prerelease, identifiers)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    for value in (a, b):
        if not isinstance(value, Version):
            raise SemverBumpError("compare_versions expects Version instances")
    key_a, key_b = _precedence_key(a), _precedence_key(b)
    return (key_a > key_b) - (key_a < key_b)


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort by precedence; equal-precedence versions are ordered by their text."""
    items = list(versions)
    for value in items:
        if not isinstance(value, Version):
            raise SemverBumpError("sort_versions expects Version instances")
    return sorted(items, key=lambda v: (_precedence_key(v), str(v)))


def _parse_titles(titles: Iterable[str]) -> tuple[ConventionalCommit, ...]:
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    commits = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit title at index {index}: {exc}") from None
    return tuple(commits)


def _covered_level(version: Version) -> BumpLevel:
    """Bump level a prerelease core already represents over its predecessor."""
    if version.minor == 0 and version.patch == 0:
        return BumpLevel.MAJOR
    if version.patch == 0:
        return BumpLevel.MINOR
    return BumpLevel.PATCH


def _bump_core(core: tuple[int, int, int], level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def _next_prerelease(current: Version, core: tuple[int, int, int], label: str) -> tuple[str, str]:
    pre = current.prerelease
    if core == current.core and len(pre) >= 2 and pre[0] == label and _NUMERIC_RE.fullmatch(pre[1]):
        return label, str(int(pre[1]) + 1)
    return label, "1"


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the version that follows ``current`` given commit ``titles``."""
    version = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None and (
        not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None
    ):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    commits = _parse_titles(titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(version, version, level, commits)

    if version.is_prerelease and level <= _covered_level(version):
        core = version.core
    else:
        core = _bump_core(version.core, level)
    pre = _next_prerelease(version, core, prerelease) if prerelease is not None else ()
    result = Version(*core, prerelease=pre)
    if compare_versions(result, version) <= 0:
        raise SemverBumpError(
            f"prerelease label {prerelease!r} does not advance past {version}"
        )
    return BumpResult(version, result, level, commits)
