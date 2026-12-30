"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-104). Public API:

- :class:`SemVer` -- an immutable, validated ``MAJOR.MINOR.PATCH[-pre][+build]``
  version with SemVer 2.0.0 precedence ordering (build metadata is ignored
  for precedence).
- :func:`parse_semver` -- strict parser for version strings.
- :class:`ConventionalCommit` / :func:`parse_commit` -- strict parser for
  ``type(scope)!: description`` titles plus an optional body whose footers
  may declare ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``.
- :func:`bump_level` -- the highest :class:`BumpLevel` implied by commits.
- :func:`next_version` -- the next version for a current version and a set
  of commits, with optional pre-release identifier.

Bump rules:

- ``!`` after the type/scope, or a breaking footer -> :attr:`BumpLevel.MAJOR`.
- ``feat`` -> :attr:`BumpLevel.MINOR`.
- ``fix`` and ``perf`` -> :attr:`BumpLevel.PATCH`.
- Any other type (``docs``, ``chore``, ...) does not bump anything.

Pre-release rules (``next_version``):

- No bumpable commit -> ``None`` (no release is due).
- Stable current version, no pre-release requested -> the bumped core.
- Pre-release current version, no pre-release requested -> promotion: the
  core of the current pre-release, without the pre-release tag (the core
  already targets the next release, so it is not bumped again).
- Pre-release requested for a stable current version -> bumped core with
  ``-<id>.1``.
- Pre-release requested for a pre-release current version -> the current
  core is kept; when the identifier matches and the current tag ends in a
  number, that number is incremented, otherwise ``.1`` is used.

Errors: wrong types raise :class:`TypeError`; malformed values raise
:class:`SemverBumpError` (a :class:`ValueError` subclass) or one of its
subclasses.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional, Tuple, Union

__all__ = [
    "BumpLevel",
    "CommitParseError",
    "ConventionalCommit",
    "InvalidVersionError",
    "SemVer",
    "SemverBumpError",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_semver",
]


class SemverBumpError(ValueError):
    """Base class for malformed values rejected by this module."""


class InvalidVersionError(SemverBumpError):
    """A version string or pre-release identifier is not valid SemVer."""


class CommitParseError(SemverBumpError):
    """A commit title or body is not a conventional commit."""


class BumpLevel(enum.IntEnum):
    """Size of a release bump; higher values dominate."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-((?:{_NUMERIC_ID}|{_ALNUM_ID})(?:\.(?:{_NUMERIC_ID}|{_ALNUM_ID}))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\r\n]*\S[^\r\n]*)"
)
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: [^\r\n]*\S[^\r\n]*")

_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:  # rejects bool and int subclasses
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise InvalidVersionError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class SemVer:
    """An immutable SemVer 2.0.0 version.

    ``prerelease`` and ``build`` are tuples of identifier strings. Instances
    validate their fields on construction and compare by SemVer precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        for field_name, ids, allow_leading_zero in (
            ("prerelease", self.prerelease, False),
            ("build", self.build, True),
        ):
            if type(ids) is not tuple:
                raise TypeError(f"{field_name} must be a tuple of str")
            for ident in ids:
                if type(ident) is not str:
                    raise TypeError(f"{field_name} identifiers must be str")
                if not _PRERELEASE_ID_RE.fullmatch(ident):
                    raise InvalidVersionError(f"invalid {field_name} identifier: {ident!r}")
                if not allow_leading_zero and ident.isdigit() and len(ident) > 1 and ident[0] == "0":
                    raise InvalidVersionError(f"numeric prerelease identifier has leading zero: {ident!r}")

    @property
    def core(self) -> Tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _precedence_key(self) -> tuple:
        if not self.prerelease:
            pre_key: tuple = (1,)
        else:
            idents = []
            for ident in self.prerelease:
                if ident.isdigit():
                    idents.append((0, int(ident), ""))
                else:
                    idents.append((1, 0, ident))
            pre_key = (0, tuple(idents))
        return (self.core, pre_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence_key() < other._precedence_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence_key() <= other._precedence_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence_key() > other._precedence_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._precedence_key() >= other._precedence_key()


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``.

    No ``v`` prefix and no surrounding whitespace are accepted.
    """
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise InvalidVersionError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit.

    ``type`` is lower-cased; ``breaking`` is True when the title has ``!`` or
    the body has a breaking-change footer.
    """

    type: str
    scope: Optional[str]
    description: str
    breaking: bool

    @property
    def level(self) -> Optional[BumpLevel]:
        """The bump this commit implies, or ``None`` when it implies none."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type)


def parse_commit(title: object, body: object = "") -> ConventionalCommit:
    """Parse a conventional commit title and optional body.

    The title must look like ``type(scope)!: description``. The body, when
    given, is scanned for ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footers.
    """
    if type(title) is not str:
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    if type(body) is not str:
        raise TypeError(f"body must be a str, not {type(body).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitParseError(f"not a conventional commit title: {title!r}")
    breaking = match.group("bang") is not None
    if not breaking:
        breaking = any(_BREAKING_FOOTER_RE.fullmatch(line) for line in body.splitlines())
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=breaking,
    )


CommitInput = Union[str, ConventionalCommit]


def _coerce_commits(commits: object) -> list:
    if isinstance(commits, (str, bytes, bytearray)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of str or ConventionalCommit")
    parsed = []
    for item in commits:
        if type(item) is ConventionalCommit:
            parsed.append(item)
        elif type(item) is str:
            parsed.append(parse_commit(item))
        else:
            raise TypeError(f"commit must be a str or ConventionalCommit, not {type(item).__name__}")
    return parsed


def bump_level(commits: Iterable[CommitInput]) -> Optional[BumpLevel]:
    """Return the highest bump implied by ``commits``, or ``None``.

    Order of the input does not affect the result. Malformed commits raise.
    """
    levels = [c.level for c in _coerce_commits(commits) if c.level is not None]
    return max(levels) if levels else None


def _coerce_version(current: object) -> SemVer:
    if type(current) is SemVer:
        return current
    return parse_semver(current)


def _validate_prerelease_id(prerelease: object) -> Optional[str]:
    if prerelease is None:
        return None
    if type(prerelease) is not str:
        raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
    if not _PRERELEASE_ID_RE.fullmatch(prerelease):
        raise InvalidVersionError(f"invalid prerelease identifier: {prerelease!r}")
    if prerelease.isdigit():
        raise InvalidVersionError(f"prerelease identifier must not be numeric: {prerelease!r}")
    return prerelease


def _bump_core(current: SemVer, level: BumpLevel) -> Tuple[int, int, int]:
    if level is BumpLevel.MAJOR:
        return (current.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (current.major, current.minor + 1, 0)
    return (current.major, current.minor, current.patch + 1)


def next_version(
    current: object,
    commits: Iterable[CommitInput],
    *,
    prerelease: Optional[str] = None,
) -> Optional[SemVer]:
    """Return the next version implied by ``commits``, or ``None``.

    ``current`` is a :class:`SemVer` or a strict SemVer string. ``commits``
    holds titles (``str``) or :class:`ConventionalCommit` values. ``prerelease``
    is an optional identifier such as ``"rc"``. See the module docstring for
    the full rules.
    """
    version = _coerce_version(current)
    pre_id = _validate_prerelease_id(prerelease)
    level = bump_level(commits)
    if level is None:
        return None

    if pre_id is None:
        if version.prerelease:
            return SemVer(*version.core)
        return SemVer(*_bump_core(version, level))

    number = 1
    if version.prerelease:
        core = version.core
        pre = version.prerelease
        if len(pre) == 2 and pre[0] == pre_id and pre[1].isdigit():
            number = int(pre[1]) + 1
    else:
        core = _bump_core(version, level)
    return SemVer(*core, prerelease=(pre_id, str(number)))
