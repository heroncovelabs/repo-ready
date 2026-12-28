"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-044). ``next_version`` takes the current
version and an iterable of commit titles and returns a ``BumpResult``.

Bump rules:

- A ``!`` before the colon (``feat!: ...``, ``fix(api)!: ...``) is a breaking
  change and bumps MAJOR. While the major version is ``0`` a breaking change
  bumps MINOR instead (initial development, SemVer item 4).
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH; every other type
  (``docs``, ``chore``, ``refactor``, ...) does not trigger a release.
- The highest bump across all commits wins. With no releasable commits the
  version is returned unchanged.

Prerelease handling:

- From a release, ``prerelease="rc"`` yields ``<bumped>-rc.1``.
- From a prerelease, the bump is measured against its target release: when
  ``1.3.0-rc.2`` already covers the bump (e.g. a ``feat``), the core is kept and
  the counter advances to ``1.3.0-rc.3``; a bigger bump (e.g. breaking) moves
  the core to ``2.0.0-rc.1``. Without a label the prerelease graduates to its
  release (``1.3.0-rc.2`` -> ``1.3.0``).
- The result must have higher precedence than the current version, so
  switching to a lower label (``beta`` -> ``alpha``) is rejected.

Build metadata on the current version is accepted, ignored for precedence and
dropped from the result. Commit titles keep their input order in the result.
Every invalid input raises ``SemverBumpError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

__all__ = [
    "Bump",
    "BumpResult",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "next_version",
    "parse_commit_title",
    "sort_versions",
]

# All patterns are applied with ``fullmatch``.
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class Bump(IntEnum):
    """Release bump levels, ordered so the highest one wins."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS = {"feat": Bump.MINOR, "fix": Bump.PATCH, "perf": Bump.PATCH}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_identifiers(identifiers: object, field: str, *, numeric_strict: bool) -> None:
    if not isinstance(identifiers, tuple):
        raise SemverBumpError(f"{field} must be a tuple of strings")
    for identifier in identifiers:
        if not isinstance(identifier, str) or not _IDENTIFIER_RE.fullmatch(identifier):
            raise SemverBumpError(f"invalid {field} identifier: {identifier!r}")
        if numeric_strict and identifier.isdigit() and not _NUMERIC_RE.fullmatch(identifier):
            raise SemverBumpError(f"numeric {field} identifier has a leading zero: {identifier!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Use ``precedence_key`` to compare versions."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not _is_int(value) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")
        _check_identifiers(self.prerelease, "prerelease", numeric_strict=True)
        _check_identifiers(self.build, "build", numeric_strict=False)

    @classmethod
    def parse(cls, text: object) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"invalid SemVer version: {text!r}")
        major, minor, patch, prerelease, build = match.groups()
        return cls(
            int(major),
            int(minor),
            int(patch),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def core(self) -> Version:
        """The ``MAJOR.MINOR.PATCH`` release this version belongs to."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        if not self.prerelease:
            pre: tuple = (1,)
        else:
            pre = (0, *((0, int(p), "") if p.isdigit() else (1, 0, p) for p in self.prerelease))
        return (self.major, self.minor, self.patch, pre)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort ascending by precedence; equal precedence is ordered by build metadata."""
    items = list(versions)
    for item in items:
        if not isinstance(item, Version):
            raise SemverBumpError(f"expected Version, got {type(item).__name__}")
    return sorted(items, key=lambda v: (v.precedence_key(), v.build))


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed ``type(scope)!: description`` commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        """The bump this commit asks for, before the major-zero adjustment."""
        if self.breaking:
            return Bump.MAJOR
        return _TYPE_BUMPS.get(self.type, Bump.NONE)


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse one conventional commit title; surrounding whitespace is ignored."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title.strip())
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("breaking") is not None,
        description=match.group("description").rstrip(),
    )


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``next == current`` when nothing is released."""

    current: Version
    next: Version
    bump: Bump
    commits: tuple[ConventionalCommit, ...]
    ignored: tuple[str, ...]


def _parse_titles(titles: object, strict: bool) -> tuple[tuple[ConventionalCommit, ...], tuple[str, ...]]:
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of strings")
    commits: list[ConventionalCommit] = []
    ignored: list[str] = []
    for index, title in enumerate(titles):
        if not isinstance(title, str):
            raise SemverBumpError(f"commit title #{index} must be a string, got {type(title).__name__}")
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError:
            if strict:
                raise SemverBumpError(f"commit title #{index} is not conventional: {title!r}") from None
            ignored.append(title)
    return tuple(commits), tuple(ignored)


def _apply(core: Version, bump: Bump) -> Version:
    if bump is Bump.MAJOR:
        return Version(core.major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(core.major, core.minor + 1, 0)
    return Version(core.major, core.minor, core.patch + 1)


def _covers(core: Version, bump: Bump) -> bool:
    """Whether releasing ``core`` already satisfies ``bump`` from its predecessor."""
    if bump is Bump.MAJOR:
        return core.minor == 0 and core.patch == 0
    if bump is Bump.MINOR:
        return core.patch == 0
    return True


def _next_prerelease(current: Version, base: Version, label: str) -> tuple[str, ...]:
    pre = current.prerelease
    if current.core == base and len(pre) >= 2 and pre[0] == label and pre[1].isdigit():
        return (label, str(int(pre[1]) + 1))
    return (label, "1")


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Return the next version for ``current`` given conventional commit ``titles``.

    ``prerelease`` is a single alphanumeric label such as ``"rc"``. With
    ``strict=False`` non-conventional titles (e.g. merge commits) are skipped
    and reported in ``BumpResult.ignored`` instead of raising.
    """
    version = current if isinstance(current, Version) else Version.parse(current)
    if prerelease is not None and (not isinstance(prerelease, str) or not _LABEL_RE.fullmatch(prerelease)):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    if not isinstance(strict, bool):
        raise SemverBumpError("strict must be a bool")
    commits, ignored = _parse_titles(titles, strict)

    bump = max((commit.bump for commit in commits), default=Bump.NONE)
    if bump is Bump.MAJOR and version.major == 0:
        bump = Bump.MINOR
    if bump is Bump.NONE:
        return BumpResult(version, version, bump, commits, ignored)

    core = version.core
    base = core if version.prerelease and _covers(core, bump) else _apply(core, bump)
    if prerelease is None:
        candidate = base
    else:
        candidate = Version(base.major, base.minor, base.patch, _next_prerelease(version, base, prerelease))
    if candidate.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"next version {candidate} would not be greater than {version}")
    return BumpResult(version, candidate, bump, commits, ignored)
