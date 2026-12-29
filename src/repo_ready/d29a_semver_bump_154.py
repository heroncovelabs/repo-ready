"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- ``parse_version(text)`` strictly parses ``MAJOR.MINOR.PATCH[-pre][+build]``.
- ``parse_commit_title(title)`` parses ``type(scope)!: description``; returns
  ``None`` for titles that are not conventional commits.
- ``next_version(current, titles, *, prerelease=None)`` returns a
  ``BumpResult`` describing the release.

Bump rules: a ``!`` after the type/scope (breaking change) gives a major bump;
``feat`` gives minor; ``fix`` and ``perf`` give patch; other types give no
bump.  The highest level wins.  Build metadata is dropped from the result.

Prerelease handling follows npm's semantics: when the current version is a
prerelease ``B-pre``, a bump that ``B`` already satisfies releases ``B``
(major from ``X.0.0-pre``, minor from ``X.Y.0-pre``, patch from anything).
With ``prerelease="rc"`` the result is ``<base>-rc.N``, where ``N`` counts up
when the current version is already ``<base>-rc.N`` for the same base.

Input validation: wrong types raise ``TypeError``; malformed versions, empty or
multi-line titles, and invalid prerelease tags raise ``ValueError``.  Titles
that are well-formed strings but not conventional commits are reported in
``BumpResult.ignored`` rather than failing the run.  All output tuples are
sorted, so the result does not depend on the order of the input titles.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "SemVer",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

BumpLevel = Literal["major", "minor", "patch"]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:" + _NUMERIC + r"|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"([A-Za-z]+)(?:\(([^()\r\n]*)\))?(!)?: (.+)"
)
_TAG_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")

_LEVEL_BY_TYPE: dict[str, BumpLevel] = {"feat": "minor", "fix": "patch", "perf": "patch"}
_RANK: dict[str | None, int] = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: str | None = None
    build: str | None = None

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease is not None:
            text += f"-{self.prerelease}"
        if self.build is not None:
            text += f"+{self.build}"
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """One conventional commit title.  ``level`` is None for types that do not bump."""

    title: str
    type: str
    scope: str | None
    description: str
    breaking: bool
    level: BumpLevel | None


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``.

    ``next_version`` is None when no commit calls for a release.
    ``considered`` holds every conventional commit, sorted by title.
    ``ignored`` holds the titles that are not conventional, sorted.
    """

    current: str
    level: BumpLevel | None
    next_version: str | None
    considered: tuple[ConventionalCommit, ...]
    ignored: tuple[str, ...]


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string; raise ``ValueError`` if it is malformed."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(int(major), int(minor), int(patch), pre, build)


def _check_title(title: object) -> str:
    if not isinstance(title, str):
        raise TypeError(f"commit title must be str, not {type(title).__name__}")
    if "\n" in title or "\r" in title:
        raise ValueError("commit title must be a single line")
    if not title.strip():
        raise ValueError("commit title must not be empty")
    return title


def parse_commit_title(title: str) -> ConventionalCommit | None:
    """Parse ``type(scope)!: description``.

    Returns None when the title is well-formed text but not a conventional
    commit.  Raises ``TypeError``/``ValueError`` for invalid input.
    """
    _check_title(title)
    match = _TITLE_RE.fullmatch(title)
    if match is None or not match.group(4).strip():
        return None
    commit_type = match.group(1).lower()
    scope = match.group(2)
    breaking = match.group(3) is not None
    level: BumpLevel | None = "major" if breaking else _LEVEL_BY_TYPE.get(commit_type)
    return ConventionalCommit(
        title=title,
        type=commit_type,
        scope=scope,
        description=match.group(4),
        breaking=breaking,
        level=level,
    )


def _release_base(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    """Base ``(major, minor, patch)`` of the release for ``level`` from ``current``."""
    major, minor, patch = current.major, current.minor, current.patch
    if current.prerelease is not None:
        if level == "major" and minor == 0 and patch == 0:
            return major, minor, patch
        if level == "minor" and patch == 0:
            return major, minor, patch
        if level == "patch":
            return major, minor, patch
    if level == "major":
        return major + 1, 0, 0
    if level == "minor":
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(
    current: str,
    titles: Sequence[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version implied by ``titles`` after ``current``.

    ``titles`` must be a list or tuple of strings.  ``prerelease`` is an
    optional tag such as ``"rc"``; when given, the result is ``<base>-<tag>.N``.
    """
    current_version = parse_version(current)
    if not isinstance(titles, (list, tuple)):
        raise TypeError(f"titles must be a list or tuple, not {type(titles).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be str or None, not {type(prerelease).__name__}")
        if not _TAG_RE.fullmatch(prerelease):
            raise ValueError(f"invalid prerelease tag: {prerelease!r}")

    commits: list[ConventionalCommit] = []
    ignored: list[str] = []
    for title in titles:
        _check_title(title)
        parsed = parse_commit_title(title)
        if parsed is None:
            ignored.append(title)
        else:
            commits.append(parsed)

    level: BumpLevel | None = None
    for commit in commits:
        if _RANK[commit.level] > _RANK[level]:
            level = commit.level

    considered = tuple(sorted(commits, key=lambda c: c.title))
    ignored_sorted = tuple(sorted(ignored))

    if level is None:
        return BumpResult(str(current_version), None, None, considered, ignored_sorted)

    major, minor, patch = _release_base(current_version, level)
    base = f"{major}.{minor}.{patch}"
    if prerelease is None:
        version = base
    else:
        number = 1
        if current_version.prerelease is not None and (
            current_version.major,
            current_version.minor,
            current_version.patch,
        ) == (major, minor, patch):
            found = re.fullmatch(
                re.escape(prerelease) + r"\.([0-9]+)", current_version.prerelease
            )
            if found is not None:
                number = int(found.group(1)) + 1
        version = f"{base}-{prerelease}.{number}"

    return BumpResult(str(current_version), level, version, considered, ignored_sorted)
