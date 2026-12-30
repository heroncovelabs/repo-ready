"""Compute the next SemVer 2.0.0 version from conventional commit records.

Pure standard library. The public entry points are:

- ``parse_version`` / ``Version``: strict SemVer 2.0.0 core + pre-release
  parsing and precedence ordering.  Build metadata is validated and dropped
  (it does not take part in precedence).
- ``parse_commit`` / ``ConventionalCommit``: strict Conventional Commits
  title parsing (``type(scope)!: description``) plus breaking-change footer
  detection in the body (``BREAKING CHANGE:`` or ``BREAKING-CHANGE:``).
- ``bump_level``: the highest ``BumpLevel`` implied by a sequence of commits.
- ``next_version``: the next release version for a current version and a
  sequence of commits, optionally as a pre-release (``rc``, ``beta``, ...).

Bump rules (highest applicable wins; the result does not depend on order):

- breaking change (``!`` marker or breaking footer, any type): MAJOR
  (also applies to ``0.y.z``; the result is ``(X+1).0.0``);
- ``feat``: MINOR;
- ``fix`` and ``perf``: PATCH;
- any other well-formed type (``docs``, ``chore``, ``ci`` ...): no release.

Input validation is strict: wrong types raise ``TypeError``; malformed
versions or titles raise ``SemverBumpError`` (a ``ValueError``).  Every
commit record is validated, including those that would not change the
result.  Only ``None`` means "not given".
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Union

__all__ = [
    "BumpLevel",
    "CommitRecord",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release size implied by a commit; higher values dominate."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


_CORE_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_IDENT_RE = re.compile(r"^[0-9A-Za-z-]+$")
_NUMERIC_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BUILD_RE = re.compile(r"^[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*$")
_PRERELEASE_LABEL_RE = re.compile(r"^[A-Za-z][0-9A-Za-z-]*$")
_TITLE_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\r\n]*\S)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)

_BUMP_BY_TYPE: dict[str, BumpLevel] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}

PrereleaseIdentifier = Union[int, str]


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be >= 0, got {value}")
    return value


def _check_identifier(value: object) -> PrereleaseIdentifier:
    if type(value) is int:
        if value < 0:
            raise SemverBumpError(f"numeric prerelease identifier must be >= 0, got {value}")
        return value
    if type(value) is not str:
        raise TypeError(
            "prerelease identifiers must be str or int, "
            f"not {type(value).__name__}"
        )
    if not _IDENT_RE.match(value):
        raise SemverBumpError(f"invalid prerelease identifier: {value!r}")
    if _NUMERIC_RE.match(value) is None and value.isdigit():
        raise SemverBumpError(f"numeric prerelease identifier has leading zeros: {value!r}")
    return value


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version.

    ``prerelease`` holds dot-separated identifiers: numeric identifiers are
    ``int`` and alphanumeric ones are ``str``.  An empty tuple means a final
    release.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[PrereleaseIdentifier, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if type(self.prerelease) is not tuple:
            raise TypeError(
                f"prerelease must be a tuple, not {type(self.prerelease).__name__}"
            )
        for ident in self.prerelease:
            _check_identifier(ident)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        return text

    @property
    def core(self) -> tuple[int, int, int]:
        """The ``(major, minor, patch)`` triple."""
        return (self.major, self.minor, self.patch)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _key(self) -> tuple:
        if self.prerelease:
            idents = tuple(
                (0, part) if isinstance(part, int) else (1, part)
                for part in self.prerelease
            )
            return (self.major, self.minor, self.patch, 0, idents)
        return (self.major, self.minor, self.patch, 1, ())

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``.

    No ``v`` prefix, no surrounding whitespace, no leading zeros.  Build
    metadata is validated and discarded.
    """
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    core_and_pre, plus, build = text.partition("+")
    if plus and not _BUILD_RE.match(build):
        raise SemverBumpError(f"invalid build metadata in version: {text!r}")
    core, dash, pre = core_and_pre.partition("-")
    match = _CORE_RE.match(core)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version: {text!r}")
    prerelease: tuple[PrereleaseIdentifier, ...] = ()
    if dash:
        parts = pre.split(".")
        for part in parts:
            if not _IDENT_RE.match(part):
                raise SemverBumpError(f"invalid SemVer version: {text!r}")
        prerelease = tuple(_identifier_from_text(part, text) for part in parts)
    try:
        major, minor, patch = (int(group) for group in match.groups())
    except ValueError as exc:  # e.g. integer exceeds the digit limit
        raise SemverBumpError(f"version component too large: {text!r}") from exc
    return Version(major, minor, patch, prerelease)


def _identifier_from_text(part: str, text: str) -> PrereleaseIdentifier:
    if part.isdigit():
        if _NUMERIC_RE.match(part) is None:
            raise SemverBumpError(f"numeric prerelease identifier has leading zeros: {text!r}")
        try:
            return int(part)
        except ValueError as exc:
            raise SemverBumpError(f"prerelease identifier too large: {text!r}") from exc
    return part


@dataclass(frozen=True)
class CommitRecord:
    """A commit given as its title plus an optional message body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise TypeError(f"title must be a str, not {type(self.title).__name__}")
        if type(self.body) is not str:
            raise TypeError(f"body must be a str, not {type(self.body).__name__}")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commits title.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent, and
    ``bump`` is the ``BumpLevel`` the commit implies (``None`` when it does
    not cause a release).
    """

    type: str
    scope: str | None
    description: str
    breaking: bool
    bump: BumpLevel | None


def parse_commit(record: object) -> ConventionalCommit:
    """Parse a commit given as a title ``str`` or a ``CommitRecord``.

    Raises ``TypeError`` for other types and ``SemverBumpError`` for titles
    that are not Conventional Commits (``type(scope)!: description``).
    """
    if isinstance(record, CommitRecord):
        title, body = record.title, record.body
    elif type(record) is str:
        title, body = record, ""
    else:
        raise TypeError(
            f"commit must be a str or CommitRecord, not {type(record).__name__}"
        )
    match = _TITLE_RE.match(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    commit_type = match.group("type").lower()
    scope = match.group("scope")
    breaking = bool(match.group("bang")) or _BREAKING_FOOTER_RE.search(body) is not None
    if breaking:
        bump: BumpLevel | None = BumpLevel.MAJOR
    else:
        bump = _BUMP_BY_TYPE.get(commit_type)
    return ConventionalCommit(
        type=commit_type,
        scope=scope,
        description=match.group("description"),
        breaking=breaking,
        bump=bump,
    )


def _as_commit_list(commits: object) -> list[ConventionalCommit]:
    if isinstance(commits, (str, bytes, CommitRecord)):
        raise TypeError("commits must be an iterable of commit records, not a single record")
    if not isinstance(commits, Iterable):
        raise TypeError(f"commits must be an iterable, not {type(commits).__name__}")
    return [parse_commit(item) for item in commits]


def bump_level(commits: Iterable[object]) -> BumpLevel | None:
    """Return the highest ``BumpLevel`` implied by ``commits``.

    Returns ``None`` when no commit causes a release.  Every record is
    validated, even when it cannot change the result.
    """
    levels = [c.bump for c in _as_commit_list(commits) if c.bump is not None]
    return max(levels) if levels else None


def _bump_core(base: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = base.core
    if base.is_prerelease:
        # A pre-release X.Y.Z-pre already anticipates the release X.Y.Z, so a
        # bump that the release already covers does not move the core again.
        if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
            return (major, minor, patch)
        if level is BumpLevel.MINOR and patch == 0:
            return (major, minor, patch)
        if level is BumpLevel.PATCH:
            return (major, minor, patch)
    if level is BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def next_version(
    current: object,
    commits: Iterable[object],
    *,
    prerelease: str | None = None,
) -> Version | None:
    """Return the next version implied by ``commits``, or ``None``.

    ``current`` is a ``Version`` or a SemVer string.  The bump is applied to
    the ``major.minor.patch`` core of ``current``.  When ``current`` is a
    pre-release, a bump that its core already anticipates is absorbed, as in
    npm/semver: ``1.3.0-rc.1`` + ``feat`` -> ``1.3.0``, but ``1.2.3-rc.1`` +
    ``feat`` -> ``1.3.0``.  ``None`` is returned when no commit causes a
    release.

    With ``prerelease`` (for example ``"rc"``) the result is
    ``core-<prerelease>.1``.  If ``current`` already is a pre-release of the
    same core and label whose last identifier is numeric, that number is
    incremented instead (``1.3.0-rc.1`` + ``feat`` + ``rc`` -> ``1.3.0-rc.2``).
    """
    base = current if isinstance(current, Version) else parse_version(current)
    level = bump_level(commits)
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
        if not _PRERELEASE_LABEL_RE.match(prerelease):
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    if level is None:
        return None
    core = _bump_core(base, level)
    if prerelease is None:
        return Version(*core)
    if (
        base.prerelease
        and base.core == core
        and base.prerelease[0] == prerelease
        and len(base.prerelease) >= 2
        and isinstance(base.prerelease[-1], int)
    ):
        new_pre: tuple[PrereleaseIdentifier, ...] = (
            *base.prerelease[:-1],
            base.prerelease[-1] + 1,
        )
    else:
        new_pre = (prerelease, 1)
    return Version(*core, prerelease=new_pre)

