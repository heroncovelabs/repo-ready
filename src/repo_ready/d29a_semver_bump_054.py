"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Bump rules (highest level across all titles wins, input order is irrelevant):

- ``type!:`` or ``type(scope)!:`` (breaking change)  -> MAJOR
- ``feat``                                             -> MINOR
- ``fix`` and ``perf``                                 -> PATCH
- any other well-formed conventional type, or a title
  that is not in conventional form at all              -> NONE

Prerelease handling follows the usual npm-style rules: releasing from a
prerelease ``X.Y.Z-pre`` drops the prerelease when the core version already
covers the requested bump (``MAJOR`` with ``Y == Z == 0``, ``MINOR`` with
``Z == 0``, or any ``PATCH``).  An optional ``prerelease`` identifier such as
``"rc"`` or ``"beta.x"`` produces ``X.Y.Z-rc.1`` and then increments the
trailing number on later calls with the same core version.

Only the standard library is used.  Invalid arguments raise ``TypeError``
(wrong Python type) or ``ValueError`` (wrong value) and never produce a
partial result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "NextVersion",
    "ParsedCommit",
    "SemVer",
    "bump_version",
    "highest_bump",
    "next_version",
    "parse_commit_title",
    "parse_semver",
]

_SEMVER_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?",
    re.ASCII,
)
_PRERELEASE_RE = re.compile(
    r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*",
    re.ASCII,
)
_CONVENTIONAL_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S.*)",
    re.ASCII,
)
_NUMERIC_RE = re.compile(r"[0-9]+", re.ASCII)

_LEVEL_BY_TYPE = {
    "feat": "minor",
    "fix": "patch",
    "perf": "patch",
}


class BumpLevel(IntEnum):
    """Size of a version change; larger values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    ``prerelease`` and ``build`` hold the dot-separated identifiers without the
    leading ``-`` or ``+``; both are empty tuples when absent.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ParsedCommit:
    """One commit title after classification.

    ``type`` is lower-cased and ``None`` when the title is not conventional.
    """

    title: str
    type: str | None
    scope: str | None
    description: str | None
    breaking: bool
    level: BumpLevel


@dataclass(frozen=True)
class NextVersion:
    """Result of ``next_version``.

    When ``level`` is ``BumpLevel.NONE`` the ``version`` equals ``current``.
    """

    current: str
    version: str
    level: BumpLevel
    commits: tuple[ParsedCommit, ...]


def _check_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_level(value: object, name: str) -> BumpLevel:
    if not isinstance(value, BumpLevel):
        raise TypeError(f"{name} must be a BumpLevel, not {type(value).__name__}")
    return value


def _check_prerelease_tag(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    text = _check_str(value, "prerelease")
    if not _PRERELEASE_RE.fullmatch(text):
        raise ValueError(f"prerelease is not a valid SemVer prerelease identifier: {text!r}")
    parts = tuple(text.split("."))
    if _NUMERIC_RE.fullmatch(parts[-1]):
        raise ValueError("prerelease must end with a non-numeric identifier, e.g. 'rc' or 'beta.x'")
    return parts


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    text = _check_str(text, "version")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> ParsedCommit:
    """Classify one commit title.

    Titles that are not in conventional form are accepted and classified as
    ``BumpLevel.NONE``.  Non-string input, empty or blank titles, titles with
    surrounding whitespace, and titles containing line breaks raise
    ``ValueError`` (or ``TypeError`` for a non-string).
    """
    text = _check_str(title, "title")
    if not text:
        raise ValueError("title must not be empty")
    if text != text.strip():
        raise ValueError("title must not have leading or trailing whitespace")
    if "\n" in text or "\r" in text:
        raise ValueError("title must be a single line")

    match = _CONVENTIONAL_RE.fullmatch(text)
    if match is None:
        return ParsedCommit(text, None, None, None, False, BumpLevel.NONE)

    ctype = match.group("type").lower()
    scope = match.group("scope")
    breaking = match.group("bang") is not None
    if breaking:
        level = BumpLevel.MAJOR
    else:
        level = {"minor": BumpLevel.MINOR, "patch": BumpLevel.PATCH}.get(
            _LEVEL_BY_TYPE.get(ctype, ""), BumpLevel.NONE
        )
    return ParsedCommit(text, ctype, scope, match.group("desc"), breaking, level)


def highest_bump(commits: object) -> BumpLevel:
    """Return the largest level among already-parsed commits (NONE if empty)."""
    if not isinstance(commits, (list, tuple)):
        raise TypeError(f"commits must be a list or tuple, not {type(commits).__name__}")
    level = BumpLevel.NONE
    for index, commit in enumerate(commits):
        if not isinstance(commit, ParsedCommit):
            raise TypeError(f"commits[{index}] must be a ParsedCommit, not {type(commit).__name__}")
        if commit.level > level:
            level = commit.level
    return level


def _core_after(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    has_pre = bool(current.prerelease)
    if level is BumpLevel.MAJOR:
        if has_pre and minor == 0 and patch == 0:
            return major, 0, 0
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        if has_pre and patch == 0:
            return major, minor, 0
        return major, minor + 1, 0
    if level is BumpLevel.PATCH:
        if has_pre:
            return major, minor, patch
        return major, minor, patch + 1
    return major, minor, patch


def bump_version(
    current: object,
    level: object,
    prerelease: object = None,
) -> SemVer:
    """Return the version after applying ``level`` to ``current``.

    ``current`` may be a ``SemVer`` or a string.  Build metadata is never
    carried over.  With ``prerelease=None`` the result is a release version
    (no prerelease).  With a prerelease identifier the result is
    ``core-<identifier>.<n>``: ``n`` is 1 for a new core version and is
    incremented when ``current`` already is ``core-<identifier>.<n>``.
    ``BumpLevel.NONE`` returns ``current`` (prerelease kept, build dropped);
    requesting a prerelease with it raises ``ValueError``.
    """
    if isinstance(current, SemVer):
        base = current
    else:
        base = parse_semver(current)
    level = _check_level(level, "level")
    tag = _check_prerelease_tag(prerelease)

    if level is BumpLevel.NONE:
        if tag is not None:
            raise ValueError("a prerelease cannot be requested with BumpLevel.NONE")
        return SemVer(base.major, base.minor, base.patch, base.prerelease)

    major, minor, patch = _core_after(base, level)
    if tag is None:
        return SemVer(major, minor, patch)

    same_core = (major, minor, patch) == (base.major, base.minor, base.patch)
    number = 1
    if same_core and len(base.prerelease) == len(tag) + 1 and base.prerelease[:-1] == tag:
        last = base.prerelease[-1]
        if _NUMERIC_RE.fullmatch(last):
            number = int(last) + 1
    return SemVer(major, minor, patch, tag + (str(number),))


def next_version(
    current: object,
    titles: object,
    prerelease: object = None,
) -> NextVersion:
    """Compute the next version from ``current`` and a list of commit titles.

    ``titles`` must be a list or tuple of strings; each is validated by
    ``parse_commit_title``.  The result keeps the input order in ``commits``.
    """
    current_text = _check_str(current, "current")
    base = parse_semver(current_text)
    if not isinstance(titles, (list, tuple)):
        raise TypeError(f"titles must be a list or tuple, not {type(titles).__name__}")
    _check_prerelease_tag(prerelease)

    commits = tuple(parse_commit_title(title) for title in titles)
    level = highest_bump(commits)
    if level is BumpLevel.NONE:
        if prerelease is not None:
            raise ValueError("a prerelease cannot be requested when no commit is releasable")
        return NextVersion(current_text, current_text, level, commits)

    version = bump_version(base, level, prerelease)
    return NextVersion(current_text, str(version), level, commits)
