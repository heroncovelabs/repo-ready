"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d29a-134). ``semver_bump`` takes the current
version string and an ordered sequence of commits and returns a frozen
``BumpResult``.

Classification of each commit:

- A title is conventional when it matches ``type[(scope)][!]: description``.
  ``feat`` yields a minor bump, ``fix`` and ``perf`` a patch bump, other
  conventional types no bump.
- A ``!`` after the type/scope, or a body line starting with
  ``BREAKING CHANGE: `` or ``BREAKING-CHANGE: ``, yields a major bump for any
  conventional type.
- A non-empty title that is not conventional is ignored and listed in
  ``BumpResult.ignored``. An empty or whitespace-only title, or a title with a
  line break, is malformed and raises ``SemverBumpError``.

The overall level is the highest level among the commits. Prerelease handling
follows the npm ``semver`` convention: when the current version is a
prerelease, the pending release is its core version, so a bump is absorbed by
that core when it already covers the change (``1.0.0-rc.1`` + breaking ->
``1.0.0``; ``1.2.0-rc.1`` + feat -> ``1.2.0``; any fix -> ``1.2.3`` for
``1.2.3-rc.1``). With no releasable change the current version is returned
unchanged. ``prerelease="rc"`` requests a prerelease of the next core, numbered
``rc.1``, ``rc.2``, ... when the current version is already ``rc.N`` of the same
core.

Build metadata on the input is validated and then dropped from the result.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "BumpLevel",
    "BumpResult",
    "Commit",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
]


class SemverBumpError(ValueError):
    """Raised for malformed versions, commits, or prerelease identifiers."""


class BumpLevel(Enum):
    """Release level, ordered NONE < PATCH < MINOR < MAJOR."""

    NONE = "none"
    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"

    @property
    def rank(self) -> int:
        return _RANKS[self]


_RANKS = {BumpLevel.NONE: 0, BumpLevel.PATCH: 1, BumpLevel.MINOR: 2, BumpLevel.MAJOR: 3}

_TYPE_LEVELS: dict[str, BumpLevel] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}

_CORE = r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"{_CORE}"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ARG_RE = re.compile(r"[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][0-9A-Za-z-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\r\n]*\S)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


@dataclass(frozen=True)
class Commit:
    """A commit record: its title and optional body (for breaking footers)."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError("Commit.title must be a str")
        if not isinstance(self.body, str):
            raise TypeError("Commit.body must be a str")
        if not self.title.strip():
            raise SemverBumpError("commit title must not be empty")
        if "\n" in self.title or "\r" in self.title:
            raise SemverBumpError("commit title must be a single line")


@dataclass(frozen=True)
class ParsedCommit:
    """A conventional commit title split into its parts."""

    type: str
    scope: str | None
    breaking: bool
    description: str
    level: BumpLevel


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``semver_bump``.

    ``bumping`` lists the titles that raised the level and ``ignored`` the
    non-conventional titles, both sorted so the result does not depend on the
    order of the input commits.
    """

    previous: str
    version: str
    level: BumpLevel
    bumping: tuple[str, ...] = field(default_factory=tuple)
    ignored: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...]

    @property
    def core(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def render(self) -> str:
        if self.prerelease:
            return f"{self.core}-{'.'.join(self.prerelease)}"
        return self.core


def parse_version(value: object) -> Version:
    """Parse a strict SemVer 2.0.0 string. Build metadata is validated and dropped."""
    if not isinstance(value, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.fullmatch(value)
    if match is None:
        raise SemverBumpError(f"not a valid SemVer 2.0.0 version: {value!r}")
    pre = match.group("pre")
    return Version(
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
        tuple(pre.split(".")) if pre else (),
    )


def parse_commit_title(title: object) -> ParsedCommit | None:
    """Return the parsed conventional title, or ``None`` if it is not conventional."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a str")
    if not title.strip():
        raise SemverBumpError("commit title must not be empty")
    if "\n" in title or "\r" in title:
        raise SemverBumpError("commit title must be a single line")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return None
    type_ = match.group("type").lower()
    breaking = match.group("bang") is not None
    level = BumpLevel.MAJOR if breaking else _TYPE_LEVELS.get(type_, BumpLevel.NONE)
    return ParsedCommit(
        type=type_,
        scope=match.group("scope"),
        breaking=breaking,
        description=match.group("description"),
        level=level,
    )


def _commit_level(commit: Commit, parsed: ParsedCommit) -> BumpLevel:
    if parsed.breaking or _BREAKING_FOOTER_RE.search(commit.body):
        return BumpLevel.MAJOR
    return parsed.level


def _validate_prerelease(prerelease: object) -> str | None:
    if prerelease is None:
        return None
    if not isinstance(prerelease, str):
        raise TypeError("prerelease must be a str or None")
    if _PRERELEASE_ARG_RE.fullmatch(prerelease) is None:
        raise SemverBumpError(f"invalid prerelease identifier: {prerelease!r}")
    return prerelease


def _core_after(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    """Core version reached by applying ``level`` to ``current``."""
    major, minor, patch = current.major, current.minor, current.patch
    if current.prerelease:
        # The prerelease core is the pending release: absorb covered bumps.
        if level is BumpLevel.MAJOR and (minor or patch):
            return major + 1, 0, 0
        if level is BumpLevel.MINOR and patch:
            return major, minor + 1, 0
        return major, minor, patch
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    if level is BumpLevel.PATCH:
        return major, minor, patch + 1
    return major, minor, patch


def _next_prerelease(current: Version, core: tuple[int, int, int], ident: str) -> tuple[str, ...]:
    """Prerelease identifiers for ``ident`` on ``core``, continuing ``ident.N`` when possible."""
    if current.prerelease and (current.major, current.minor, current.patch) == core:
        head, *rest = current.prerelease
        if head == ident:
            if not rest:
                return (ident, "1")
            if len(rest) == 1 and rest[0].isdigit():
                return (ident, str(int(rest[0]) + 1))
    return (ident, "1")


def semver_bump(
    current: object,
    commits: object,
    *,
    prerelease: object = None,
) -> BumpResult:
    """Return the next version for ``current`` given ordered ``commits``.

    ``commits`` must be a list or tuple whose items are ``Commit`` objects or
    plain title strings. ``prerelease`` is an optional identifier such as
    ``"rc"``; when given, the result is a prerelease of the next core version.
    With no releasable commit the current version is returned unchanged.
    """
    version = parse_version(current)
    ident = _validate_prerelease(prerelease)
    if not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list or tuple")

    level = BumpLevel.NONE
    bumping: list[str] = []
    ignored: list[str] = []
    for item in commits:
        if isinstance(item, str):
            item = Commit(item)
        elif not isinstance(item, Commit):
            raise TypeError("each commit must be a Commit or str")
        parsed = parse_commit_title(item.title)
        if parsed is None:
            ignored.append(item.title)
            continue
        item_level = _commit_level(item, parsed)
        if item_level is not BumpLevel.NONE:
            bumping.append(item.title)
        if item_level.rank > level.rank:
            level = item_level

    previous = version.render()
    if level is BumpLevel.NONE:
        new_version = version.render()
    else:
        core = _core_after(version, level)
        if ident is None:
            new_version = Version(*core, ()).render()
        else:
            new_version = Version(*core, _next_prerelease(version, core, ident)).render()

    return BumpResult(
        previous=previous,
        version=new_version,
        level=level,
        bumping=tuple(sorted(bumping)),
        ignored=tuple(sorted(ignored)),
    )
