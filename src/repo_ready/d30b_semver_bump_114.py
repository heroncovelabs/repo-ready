"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Rules
-----
- ``feat`` titles bump the minor version, ``fix`` and ``perf`` titles bump the
  patch version.  Other conventional types (``docs``, ``chore``, ...) and
  titles that do not follow the convention do not bump anything.
- A breaking change bumps the major version.  A title is breaking when its
  type/scope is followed by ``!`` (``feat(api)!: ...``) or when one of its
  body lines starts with ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:``.
- The release bump is the highest bump among all commits, so the result does
  not depend on commit order.  When no commit bumps anything, the result is
  ``None``.
- A pre-release current version (``1.2.0-rc.1``) that already targets the
  pending bump is graduated to its release core (``1.2.0``) instead of being
  bumped again.
- With ``prerelease=<tag>`` the result is a pre-release of the next core
  (``1.3.0-rc.1``); if the core is unchanged and the current pre-release uses
  the same tag, its trailing number is incremented (``1.2.0-rc.1`` ->
  ``1.2.0-rc.2``).  Without ``prerelease`` the result is a final release.

Only the standard library is used.  Invalid input raises :class:`TypeError`
(wrong Python type) or :class:`ValueError` (right type, wrong content).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Union

__all__ = [
    "Bump",
    "Commit",
    "ParsedCommit",
    "SemVer",
    "analyze_commits",
    "next_version",
    "parse_commit_title",
    "parse_semver",
]

_IDENTIFIER = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_IDENTIFIER_RE = re.compile(_IDENTIFIER)
_BUILD_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_SEMVER_RE = re.compile(
    r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>" + _IDENTIFIER + r"(?:\." + _IDENTIFIER + r")*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<description>\S.*)"
)
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: .*")
_NUMERIC_RE = re.compile(r"0|[1-9]\d*")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class Bump(IntEnum):
    """Size of a release bump; higher values dominate lower ones."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    ``prerelease`` and ``build`` hold dot-separated identifiers without the
    leading ``-`` / ``+``; both are empty tuples when absent.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = field(default=())
    build: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        for name, identifiers in (("prerelease", self.prerelease), ("build", self.build)):
            if type(identifiers) is not tuple:
                raise TypeError(f"{name} must be a tuple of str")
            for identifier in identifiers:
                if type(identifier) is not str:
                    raise TypeError(f"{name} identifiers must be str")
                if name == "prerelease":
                    valid = _IDENTIFIER_RE.fullmatch(identifier) is not None
                else:
                    valid = _BUILD_IDENTIFIER_RE.fullmatch(identifier) is not None
                if not valid:
                    raise ValueError(f"invalid {name} identifier: {identifier!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
    """A commit record: a title line and an optional body."""

    title: str
    body: str = ""


@dataclass(frozen=True)
class ParsedCommit:
    """The result of parsing one commit title.

    ``type`` and ``scope`` are ``None`` for titles that do not follow the
    conventional commit format; such commits have ``bump == Bump.NONE``.
    """

    title: str
    type: str | None
    scope: str | None
    description: str | None
    breaking: bool
    bump: Bump


CommitLike = Union[Commit, str]


def _check_title(title: object) -> str:
    if type(title) is not str:
        raise TypeError(f"commit title must be str, not {type(title).__name__}")
    if "\n" in title or "\r" in title:
        raise ValueError("commit title must be a single line")
    if not title.strip():
        raise ValueError("commit title must not be empty")
    return title.strip()


def parse_commit_title(title: str) -> ParsedCommit:
    """Parse one conventional commit title such as ``feat(api)!: drop v1``.

    Titles that do not match the convention are returned with no bump; they
    are not errors.
    """
    text = _check_title(title)
    match = _TITLE_RE.fullmatch(text)
    if match is None:
        return ParsedCommit(text, None, None, None, False, Bump.NONE)
    commit_type = match.group("type")
    bump = Bump.NONE
    if commit_type in _MINOR_TYPES:
        bump = Bump.MINOR
    elif commit_type in _PATCH_TYPES:
        bump = Bump.PATCH
    breaking = match.group("bang") is not None
    return ParsedCommit(
        title=text,
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=breaking,
        bump=Bump.MAJOR if breaking else bump,
    )


def _coerce_commit(item: object) -> tuple[str, str]:
    if type(item) is str:
        return _check_title(item), ""
    if type(item) is Commit:
        title = _check_title(item.title)
        body = item.body
        if type(body) is not str:
            raise TypeError(f"commit body must be str, not {type(body).__name__}")
        return title, body
    raise TypeError(f"commit must be a Commit or str, not {type(item).__name__}")


def analyze_commits(commits: Iterable[CommitLike]) -> tuple[ParsedCommit, ...]:
    """Parse every commit, keeping the input order.

    Each commit is a :class:`Commit` or a plain title ``str``.  A breaking
    footer in the body marks the commit as breaking even when its title is
    not marked with ``!``.
    """
    if isinstance(commits, (str, bytes)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of Commit or str")
    results: list[ParsedCommit] = []
    for item in commits:
        title, body = _coerce_commit(item)
        parsed = parse_commit_title(title)
        footer = any(
            _BREAKING_FOOTER_RE.fullmatch(line.rstrip()) is not None
            for line in body.splitlines()
        )
        if footer and not parsed.breaking:
            parsed = ParsedCommit(
                title=parsed.title,
                type=parsed.type,
                scope=parsed.scope,
                description=parsed.description,
                breaking=True,
                bump=Bump.MAJOR,
            )
        results.append(parsed)
    return tuple(results)


def parse_semver(version: str) -> SemVer:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string."""
    if type(version) is not str:
        raise TypeError(f"version must be str, not {type(version).__name__}")
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"not a SemVer 2.0.0 version: {version!r}")
    prerelease = tuple(match.group("prerelease").split(".")) if match.group("prerelease") else ()
    build = tuple(match.group("build").split(".")) if match.group("build") else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        prerelease,
        build,
    )


def _check_prerelease_tag(tag: object) -> tuple[str, ...]:
    if type(tag) is not str:
        raise TypeError(f"prerelease must be str or None, not {type(tag).__name__}")
    identifiers = tuple(tag.split("."))
    if not tag or any(_IDENTIFIER_RE.fullmatch(part) is None for part in identifiers):
        raise ValueError(f"invalid prerelease tag: {tag!r}")
    return identifiers


def _bump_core(core: tuple[int, int, int], level: Bump) -> tuple[int, int, int]:
    major, minor, patch = core
    if level is Bump.MAJOR:
        return (major + 1, 0, 0)
    if level is Bump.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _already_targeted(core: tuple[int, int, int], level: Bump) -> bool:
    """True when a pending pre-release core already satisfies ``level``."""
    _major, minor, patch = core
    if level is Bump.MAJOR:
        return minor == 0 and patch == 0
    if level is Bump.MINOR:
        return patch == 0
    return True


def _coerce_current(current: object) -> SemVer:
    if type(current) is SemVer:
        return current
    return parse_semver(current)  # type: ignore[arg-type]


def next_version(
    current: str | SemVer,
    commits: Sequence[CommitLike],
    *,
    prerelease: str | None = None,
) -> str | None:
    """Return the next version string, or ``None`` when nothing bumps.

    ``current`` is a SemVer string or :class:`SemVer`.  ``commits`` holds
    :class:`Commit` records or plain title strings.  ``prerelease`` is an
    optional pre-release tag such as ``"rc"``; ``None`` requests a final
    release.  Build metadata on ``current`` is dropped from the result.
    """
    base = _coerce_current(current)
    tag = None if prerelease is None else _check_prerelease_tag(prerelease)
    parsed = analyze_commits(commits)
    level = max((item.bump for item in parsed), default=Bump.NONE)
    if level is Bump.NONE:
        return None

    if base.prerelease and _already_targeted(base.core, level):
        core = base.core
    else:
        core = _bump_core(base.core, level)

    if tag is None:
        return str(SemVer(*core))

    if (
        core == base.core
        and len(base.prerelease) == len(tag) + 1
        and base.prerelease[:-1] == tag
        and _NUMERIC_RE.fullmatch(base.prerelease[-1]) is not None
    ):
        counter = int(base.prerelease[-1]) + 1
        return str(SemVer(*core, prerelease=(*tag, str(counter))))
    return str(SemVer(*core, prerelease=(*tag, "1")))
