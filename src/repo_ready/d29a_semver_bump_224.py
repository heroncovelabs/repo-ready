"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d29a-224).

Commit classification:

- ``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer in the
  commit body -> ``Bump.MAJOR`` (whatever the type).
- ``feat`` -> ``Bump.MINOR``.
- ``fix`` and ``perf`` -> ``Bump.PATCH``.
- ``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``,
  ``style`` and ``test`` -> ``Bump.NONE``.
- Any other type, or a title that is not a conventional commit title, is
  malformed and raises ``SemverBumpError``.

``next_version`` returns the highest bump required by the commits, applied to
the current version. It returns ``None`` when no release is needed. When the
current version is a prerelease (``X.Y.Z-pre``), the pending release ``X.Y.Z``
already covers the bumps implied by its base, so the prerelease is finalized
without bumping again where that is sufficient.

Results do not depend on the order of the commits.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Bump",
    "Commit",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "classify_commits",
    "highest_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles, commit records or arguments."""


class Bump(enum.IntEnum):
    """Release level required by a set of commits, ordered from least to most significant."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS: dict[str, Bump] = {
    "feat": Bump.MINOR,
    "fix": Bump.PATCH,
    "perf": Bump.PATCH,
    "build": Bump.NONE,
    "chore": Bump.NONE,
    "ci": Bump.NONE,
    "docs": Bump.NONE,
    "refactor": Bump.NONE,
    "revert": Bump.NONE,
    "style": Bump.NONE,
    "test": Bump.NONE,
}

_NUMERIC_RE = r"0|[1-9][0-9]*"
_PRE_ID_RE = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID_RE = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    r"(?P<major>{n})\.(?P<minor>{n})\.(?P<patch>{n})"
    r"(?:-(?P<pre>{pre}(?:\.{pre})*))?"
    r"(?:\+(?P<build>{build}(?:\.{build})*))?".format(
        n=_NUMERIC_RE, pre=_PRE_ID_RE, build=_BUILD_ID_RE
    )
)
_PRE_ID_FULL_RE = re.compile(_PRE_ID_RE)

_TITLE_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Build metadata is not part of the precedence and is not kept."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise SemverBumpError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative, got {value}")
        if type(self.prerelease) is not tuple:
            raise SemverBumpError("prerelease must be a tuple of identifiers")
        for ident in self.prerelease:
            if type(ident) is not str or _PRE_ID_FULL_RE.fullmatch(ident) is None:
                raise SemverBumpError(f"invalid prerelease identifier: {ident!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text


VersionLike = Union[str, Version]
CommitLike = Union[str, "Commit"]


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``.

    Build metadata is accepted and dropped. Raises ``SemverBumpError``.
    """
    if type(text) is not str:
        raise SemverBumpError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    return Version(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
    )


@dataclass(frozen=True)
class Commit:
    """A commit record: a conventional title and an optional body (for footers)."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise SemverBumpError(f"commit title must be a str, not {type(self.title).__name__}")
        if type(self.body) is not str:
            raise SemverBumpError(f"commit body must be a str, not {type(self.body).__name__}")


@dataclass(frozen=True)
class ParsedCommit:
    """A classified conventional commit."""

    type: str
    scope: str | None
    description: str
    bump: Bump
    breaking: bool


def parse_commit_title(title: object, body: object = "") -> ParsedCommit:
    """Classify one conventional commit title (and optional body). Raises ``SemverBumpError``."""
    if type(title) is not str:
        raise SemverBumpError(f"commit title must be a str, not {type(title).__name__}")
    if type(body) is not str:
        raise SemverBumpError(f"commit body must be a str, not {type(body).__name__}")
    if title == "" or title != title.strip() or "\n" in title or "\r" in title:
        raise SemverBumpError(f"commit title must be a single trimmed line: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    commit_type = match.group("type")
    if commit_type not in _TYPE_BUMPS:
        raise SemverBumpError(f"unknown commit type {commit_type!r} in {title!r}")
    if match.group("desc") != match.group("desc").rstrip():
        raise SemverBumpError(f"commit description has trailing whitespace: {title!r}")
    breaking = match.group("bang") is not None or _BREAKING_FOOTER_RE.search(body) is not None
    bump = Bump.MAJOR if breaking else _TYPE_BUMPS[commit_type]
    return ParsedCommit(
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("desc"),
        bump=bump,
        breaking=breaking,
    )


def _as_commit(item: object) -> Commit:
    if isinstance(item, Commit):
        return item
    if type(item) is str:
        return Commit(title=item)
    raise SemverBumpError(f"commit must be a str or Commit, not {type(item).__name__}")


def _as_commits(commits: object) -> list[Commit]:
    if isinstance(commits, (str, bytes, Commit)) or not isinstance(commits, Iterable):
        raise SemverBumpError("commits must be an iterable of str or Commit (not a single record)")
    return [_as_commit(item) for item in commits]


def classify_commits(commits: Iterable[CommitLike]) -> tuple[ParsedCommit, ...]:
    """Classify every commit, returning results in input order. Raises on the first malformed record."""
    return tuple(
        parse_commit_title(record.title, record.body) for record in _as_commits(commits)
    )


def highest_bump(commits: Iterable[CommitLike]) -> Bump:
    """Return the most significant bump required by ``commits`` (``Bump.NONE`` when empty)."""
    result = Bump.NONE
    for parsed in classify_commits(commits):
        if parsed.bump > result:
            result = parsed.bump
    return result


def _bump_base(version: Version, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = version.major, version.minor, version.patch
    if version.prerelease:
        # The pending release X.Y.Z already carries the bump implied by its base.
        if bump is Bump.MAJOR:
            if minor == 0 and patch == 0:
                return major, 0, 0
            return major + 1, 0, 0
        if bump is Bump.MINOR:
            if patch == 0:
                return major, minor, 0
            return major, minor + 1, 0
        return major, minor, patch
    if bump is Bump.MAJOR:
        return major + 1, 0, 0
    if bump is Bump.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(
    current: VersionLike,
    commits: Iterable[CommitLike],
    *,
    prerelease: str | None = None,
) -> str | None:
    """Return the next version string for ``current`` given ``commits``.

    ``current`` is a SemVer string or ``Version``. ``prerelease`` is an optional
    dot-separated prerelease suffix (for example ``"rc.1"``) appended to the
    result; ``None`` means no prerelease. Returns ``None`` when the commits
    require no release. Raises ``SemverBumpError`` on invalid input.
    """
    if isinstance(current, Version):
        version = current
    else:
        version = parse_version(current)
    if prerelease is not None:
        if type(prerelease) is not str:
            raise SemverBumpError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
        if not all(_PRE_ID_FULL_RE.fullmatch(ident) for ident in prerelease.split(".")):
            raise SemverBumpError(f"invalid prerelease suffix: {prerelease!r}")
    bump = highest_bump(commits)
    if bump is Bump.NONE:
        return None
    major, minor, patch = _bump_base(version, bump)
    result = Version(major=major, minor=minor, patch=patch)
    if prerelease is not None:
        result = Version(
            major=major,
            minor=minor,
            patch=patch,
            prerelease=tuple(prerelease.split(".")),
        )
    return str(result)
