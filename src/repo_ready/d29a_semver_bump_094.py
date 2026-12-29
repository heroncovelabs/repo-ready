"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Variant d29a-094. Pure standard library, no external dependencies.

Public API
----------
- :class:`SemVer` -- immutable, validated semantic version with SemVer 2.0.0
  precedence ordering (build metadata is ignored for precedence).
- :func:`parse_version` -- strict parser for ``MAJOR.MINOR.PATCH[-pre][+build]``.
- :class:`Commit` -- a commit message: ``title`` plus an optional ``body``.
- :class:`ConventionalCommit` -- a parsed conventional commit title.
- :func:`parse_commit` -- parse one title; ``None`` when it is malformed.
- :func:`bump_version` -- compute the next version from a current version and
  a sequence of commits, returning a :class:`BumpResult`.

Bump rules
----------
- A breaking change (``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
  footer in the body) bumps MAJOR, whatever the type.
- ``feat`` bumps MINOR.
- ``fix`` and ``perf`` bump PATCH.
- Any other well-formed type (``docs``, ``chore``, ``ci``, ...) does not bump.
- The strongest level among all commits wins. Malformed titles never bump and
  are reported in ``BumpResult.malformed`` in input order.

Pre-releases
------------
``prerelease`` (for example ``"rc"``) requests a pre-release identifier:

- From a release, the target core is the bumped version and the result is
  ``core-<id>.1``.
- From ``core-<id>.N`` with the same core and identifier, the result is
  ``core-<id>.(N+1)``.
- From a pre-release whose core is the target core, a new identifier starts at
  ``.1`` on that core.
- From a pre-release ``X.Y.Z-pre`` with no new level needed, the target core is
  ``X.Y.Z`` itself. A MAJOR bump from a pre-release is applied to the core only
  when the core is not already ``X.0.0``.

Without ``prerelease``, a pre-release is graduated to its core version.

When nothing would change (no bumping commits and no pre-release to graduate),
``BumpResult.next_version`` is ``None`` and ``level`` is ``"none"``.

Errors
------
- Wrong types raise :class:`TypeError`.
- Right types with an invalid value (bad version string, bad pre-release
  identifier) raise :class:`ValueError`.
- Malformed commit titles are not errors; they are reported in the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Union

__all__ = [
    "BumpResult",
    "Commit",
    "ConventionalCommit",
    "SemVer",
    "bump_version",
    "parse_commit",
    "parse_version",
]

LEVELS = ("none", "patch", "minor", "major")
_LEVEL_RANK = {name: rank for rank, name in enumerate(LEVELS)}

_BUMP_LEVEL_BY_TYPE = {"feat": "minor", "fix": "patch", "perf": "patch"}

_SEMVER_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S(?:[^\r\n]*\S)?)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_identifier(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"prerelease must be a str, not {type(value).__name__}")
    if _PRERELEASE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"invalid pre-release identifier: {value!r}")
    return value


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version.

    ``prerelease`` is a tuple of dot-separated identifiers (``("rc", "1")``),
    ``build`` a tuple of build identifiers. Both are empty when absent.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if not isinstance(self.prerelease, tuple):
            raise TypeError("prerelease must be a tuple of str")
        if not isinstance(self.build, tuple):
            raise TypeError("build must be a tuple of str")
        for ident in self.prerelease:
            if not isinstance(ident, str):
                raise TypeError("prerelease identifiers must be str")
            if not _valid_prerelease_part(ident):
                raise ValueError(f"invalid pre-release identifier: {ident!r}")
        for ident in self.build:
            if not isinstance(ident, str):
                raise TypeError("build identifiers must be str")
            if not re.fullmatch(r"[0-9A-Za-z-]+", ident):
                raise ValueError(f"invalid build identifier: {ident!r}")

    @property
    def core(self) -> "SemVer":
        """The version without pre-release and build metadata."""
        return SemVer(self.major, self.minor, self.patch)

    def _precedence(self) -> tuple:
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return (core, 1, ())
        idents = tuple(
            (0, int(part), "") if _is_numeric(part) else (1, 0, part)
            for part in self.prerelease
        )
        return (core, 0, idents)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence() < other._precedence()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence() <= other._precedence()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence() > other._precedence()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence() >= other._precedence()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _is_numeric(ident: str) -> bool:
    return re.fullmatch(r"[0-9]+", ident) is not None


def _valid_prerelease_part(ident: str) -> bool:
    if _is_numeric(ident):
        return ident == "0" or not ident.startswith("0")
    return re.fullmatch(r"[0-9A-Za-z-]+", ident) is not None


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


@dataclass(frozen=True)
class Commit:
    """A commit message: a title line and an optional body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError(f"title must be a str, not {type(self.title).__name__}")
        if not isinstance(self.body, str):
            raise TypeError(f"body must be a str, not {type(self.body).__name__}")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    title: str
    type: str
    scope: str | None
    description: str
    breaking: bool
    level: str


def _level_for(commit_type: str, breaking: bool) -> str:
    if breaking:
        return "major"
    return _BUMP_LEVEL_BY_TYPE.get(commit_type, "none")


def parse_commit(title: object, body: object = "") -> ConventionalCommit | None:
    """Parse a conventional commit title; return ``None`` if it is malformed.

    ``title`` must be a :class:`str`; ``body`` (optional) must be a :class:`str`.
    A ``!`` before the colon or a ``BREAKING CHANGE:`` footer in ``body`` marks
    the commit as breaking.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    if not isinstance(body, str):
        raise TypeError(f"body must be a str, not {type(body).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return None
    breaking = match.group("bang") is not None or (
        _BREAKING_FOOTER_RE.search(body) is not None
    )
    commit_type = match.group("type")
    return ConventionalCommit(
        title=title,
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=breaking,
        level=_level_for(commit_type, breaking),
    )


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`bump_version`.

    ``parsed`` holds the well-formed commits in input order; ``malformed`` holds
    the raw titles of the rest, in input order. ``next_version`` is ``None``
    when no release is needed.
    """

    current: SemVer
    next_version: SemVer | None
    level: str
    breaking: bool
    parsed: tuple[ConventionalCommit, ...] = field(default=())
    malformed: tuple[str, ...] = field(default=())


CommitInput = Union[str, Commit]


def _next_core(current: SemVer, level: str) -> SemVer | None:
    """Return the target core version for ``level``, or ``None`` for no change."""
    if current.prerelease:
        if level == "major" and (current.minor or current.patch):
            return SemVer(current.major + 1, 0, 0)
        return current.core
    if level == "none":
        return None
    if level == "major":
        return SemVer(current.major + 1, 0, 0)
    if level == "minor":
        return SemVer(current.major, current.minor + 1, 0)
    return SemVer(current.major, current.minor, current.patch + 1)


def _next_prerelease(
    current: SemVer, core: SemVer, identifier: str
) -> tuple[str, ...]:
    """Return the pre-release identifiers for ``core`` with ``identifier``."""
    if (
        current.prerelease
        and current.core == core
        and len(current.prerelease) >= 2
        and _is_numeric(current.prerelease[-1])
        and ".".join(current.prerelease[:-1]) == identifier
    ):
        return (identifier, str(int(current.prerelease[-1]) + 1))
    return (identifier, "1")


def bump_version(
    current: object,
    commits: Iterable[CommitInput],
    *,
    prerelease: object = None,
) -> BumpResult:
    """Compute the next version from ``current`` and ``commits``.

    ``current`` is a :class:`SemVer` or a SemVer string. ``commits`` is an
    iterable of titles (``str``) or :class:`Commit` objects; a bare ``str`` is
    rejected because it would iterate characters. ``prerelease`` is ``None``
    (no pre-release) or a pre-release identifier such as ``"rc"``.
    """
    if isinstance(current, str):
        current_version = parse_version(current)
    elif isinstance(current, SemVer):
        current_version = current
    else:
        raise TypeError(
            f"current must be a SemVer or str, not {type(current).__name__}"
        )

    if isinstance(commits, (str, bytes, bytearray)):
        raise TypeError("commits must be an iterable of commits, not a string")
    identifier = None if prerelease is None else _check_identifier(prerelease)

    parsed: list[ConventionalCommit] = []
    malformed: list[str] = []
    for item in commits:
        if isinstance(item, Commit):
            title, body = item.title, item.body
        elif isinstance(item, str):
            title, body = item, ""
        else:
            raise TypeError(
                f"commit must be a str or Commit, not {type(item).__name__}"
            )
        commit = parse_commit(title, body)
        if commit is None:
            malformed.append(title)
        else:
            parsed.append(commit)

    level = "none"
    for commit in parsed:
        if _LEVEL_RANK[commit.level] > _LEVEL_RANK[level]:
            level = commit.level
    breaking = any(commit.breaking for commit in parsed)

    core = _next_core(current_version, level)
    next_version: SemVer | None
    if core is None:
        next_version = None
    elif identifier is None:
        next_version = core
    else:
        next_version = SemVer(
            core.major,
            core.minor,
            core.patch,
            _next_prerelease(current_version, core, identifier),
        )

    return BumpResult(
        current=current_version,
        next_version=next_version,
        level=level,
        breaking=breaking,
        parsed=tuple(parsed),
        malformed=tuple(malformed),
    )
