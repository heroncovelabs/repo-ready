"""Compute next SemVer 2.0.0 versions from conventional commit titles.

Public API (standard library only):

- :func:`parse_version` / :class:`SemVer`: strict SemVer 2.0.0 parsing.
- :func:`parse_commit_title` / :class:`ConventionalCommit`: conventional
  commit title parsing (``type(scope)!: description``).
- :func:`commit_bump_level` / :func:`classify_commits`: map commits to a
  :class:`BumpLevel`.
- :func:`next_version`: compute the next version string.

Rules:

- ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers in a commit body, or a
  ``!`` before the colon in the title, give a MAJOR bump.
- ``feat`` gives MINOR; ``fix`` and ``perf`` give PATCH.
- Any other well-formed conventional type, and any title that is not a
  conventional commit, gives NONE (not releasable).
- The highest level across all commits wins; the bump is applied to the
  major/minor/patch core of the current version. Build metadata is dropped.
- With ``prerelease=`` an identifier such as ``"rc"``, the bumped core gets
  the prerelease ``-rc.1``, e.g. ``"1.0.0"`` + ``feat`` gives ``"1.1.0-rc.1"``.
- When no commit is releasable, the current version is returned unchanged.

Invalid input raises :class:`SemverError` (a ``ValueError``); wrong argument
types raise ``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "CommitClassification",
    "CommitRecord",
    "ConventionalCommit",
    "SemVer",
    "SemverError",
    "classify_commits",
    "commit_bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_IDENT = r"[0-9A-Za-z-]+"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_IDENT}(?:\.{_IDENT})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?: (?P<desc>[^\r\n]*\S[^\r\n]*)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ", re.MULTILINE)
_PRERELEASE_ID_RE = re.compile(_PRE_IDENT)


class SemverError(ValueError):
    """Raised for malformed versions, commit records or prerelease ids."""


class BumpLevel(IntEnum):
    """Release bump size; higher values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = field(default=())

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class CommitRecord:
    """A commit: its title and optional body (used for breaking footers)."""

    title: str
    body: str = ""


@dataclass(frozen=True)
class CommitClassification:
    """A commit together with the bump level it requests."""

    title: str
    level: BumpLevel
    conventional: ConventionalCommit | None


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    text = _check_text(text, "version")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverError(f"invalid SemVer version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> ConventionalCommit | None:
    """Parse a conventional commit title.

    Returns ``None`` for a well-formed string that is not a conventional
    commit. Raises :class:`SemverError` for empty or multi-line titles.
    """
    title = _check_text(title, "title")
    if not title.strip():
        raise SemverError("commit title must not be empty")
    if "\n" in title or "\r" in title:
        raise SemverError("commit title must be a single line")
    match = _TITLE_RE.fullmatch(title.strip())
    if match is None:
        return None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
        description=match.group("desc").strip(),
    )


def _as_record(commit: object) -> CommitRecord:
    if isinstance(commit, CommitRecord):
        _check_text(commit.title, "commit title")
        _check_text(commit.body, "commit body")
        return commit
    if isinstance(commit, str):
        return CommitRecord(title=commit)
    raise TypeError(
        f"commit must be CommitRecord or str, got {type(commit).__name__}"
    )


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _classify(record: CommitRecord) -> CommitClassification:
    conventional = parse_commit_title(record.title)
    if conventional is None:
        return CommitClassification(record.title, BumpLevel.NONE, None)
    if conventional.breaking or _BREAKING_FOOTER_RE.search(record.body):
        level = BumpLevel.MAJOR
    else:
        level = _TYPE_LEVELS.get(conventional.type, BumpLevel.NONE)
    return CommitClassification(record.title, level, conventional)


def commit_bump_level(commit: CommitRecord | str) -> BumpLevel:
    """Return the bump level requested by one commit."""
    return _classify(_as_record(commit)).level


def classify_commits(commits: Sequence[CommitRecord | str]) -> tuple[CommitClassification, ...]:
    """Classify each commit, preserving input order."""
    if not isinstance(commits, (list, tuple)):
        raise TypeError(f"commits must be a list or tuple, got {type(commits).__name__}")
    return tuple(_classify(_as_record(c)) for c in commits)


def _validate_prerelease_id(prerelease: object) -> str:
    prerelease = _check_text(prerelease, "prerelease")
    if not _PRERELEASE_ID_RE.fullmatch(prerelease) or prerelease.isdigit():
        raise SemverError(f"invalid prerelease identifier: {prerelease!r}")
    return prerelease


def next_version(
    current: str | SemVer,
    commits: Sequence[CommitRecord | str],
    *,
    prerelease: str | None = None,
) -> str:
    """Return the next version implied by ``commits`` applied to ``current``.

    ``prerelease`` (optional) requests a prerelease of the next version using
    that identifier, e.g. ``"rc"`` gives ``"1.1.0-rc.1"``.
    """
    if isinstance(current, SemVer):
        version = current
    else:
        version = parse_version(current)
    classifications = classify_commits(commits)
    level = max((c.level for c in classifications), default=BumpLevel.NONE)
    if prerelease is not None:
        prerelease = _validate_prerelease_id(prerelease)

    if level is BumpLevel.NONE:
        return str(version)

    major, minor, patch = version.major, version.minor, version.patch
    if level is BumpLevel.MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level is BumpLevel.MINOR:
        minor, patch = minor + 1, 0
    else:
        patch += 1
    if prerelease is None:
        return str(SemVer(major, minor, patch))

    return str(SemVer(major, minor, patch, (prerelease, "1")))
