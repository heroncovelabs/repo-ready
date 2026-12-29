"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d29a-104).

Public API:

- :func:`parse_version` -- strict ``MAJOR.MINOR.PATCH[-pre][+build]`` parser.
- :func:`parse_commit_title` / :func:`parse_commit_titles` -- strict
  Conventional Commits title parser (``type(scope)!: description``).
- :func:`next_version` -- the release version implied by a list of titles.
- :class:`SemVer`, :class:`ConventionalCommit`, :class:`BumpLevel` -- typed
  records.  ``SemVer`` objects order by SemVer 2.0.0 precedence.

Bump rules (highest level across all titles wins, order is irrelevant):

- a breaking change (``!`` after the type/scope) -> MAJOR;
- ``feat`` -> MINOR;
- ``fix`` and ``perf`` -> PATCH;
- any other type (``docs``, ``chore``, ``ci``, ...) -> no release.

If no title implies a release, :func:`next_version` returns ``None``.

Pre-release handling:

- ``current`` already a pre-release (e.g. ``1.2.0-rc.1``): the pending base
  version is kept (``1.2.0``) unless the titles need a larger bump than that
  base covers (a breaking change moves ``1.2.0-rc.1`` to ``2.0.0``; a ``feat``
  moves ``1.2.1-rc.1`` to ``1.3.0``).
- ``prerelease=`` given (e.g. ``"rc"``): the bumped base version is suffixed
  with ``-<id>.1``; if ``current`` is already ``<id>.N`` for the same base
  version, the counter is incremented to ``<id>.N+1`` instead.

Malformed input raises :class:`SemVerBumpError` (a :class:`ValueError`);
values of the wrong Python type raise :class:`TypeError`.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from collections.abc import Iterable

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "SemVerBumpError",
    "next_version",
    "parse_commit_title",
    "parse_commit_titles",
    "parse_version",
]

_NUMERIC_ID_RE = re.compile(r"0|[1-9][0-9]*")
_ALNUM_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_PRERELEASE_ID_RE = re.compile(r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)")
_SEMVER_RE = re.compile(
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9_./-]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\s](?:[^\r\n]*[^\s])?)"
)

_PRERELEASE_MAX_IDENTIFIERS = 32


class SemVerBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease identifiers."""


class BumpLevel(enum.IntEnum):
    """Release level implied by a commit; higher values dominate."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "feat": BumpLevel.MINOR,
}


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:  # noqa: E721 - exclude bool and int subclasses
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemVerBumpError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version.

    ``prerelease`` holds dot-separated identifiers: ints for numeric ones,
    strings for alphanumeric ones.  ``build`` is ignored for equality and
    ordering, as the specification requires.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple")
        if len(self.prerelease) > _PRERELEASE_MAX_IDENTIFIERS:
            raise SemVerBumpError("too many prerelease identifiers")
        for ident in self.prerelease:
            if type(ident) is int:
                if ident < 0:
                    raise SemVerBumpError(f"negative prerelease identifier {ident}")
            elif type(ident) is str:
                if not _PRERELEASE_ID_RE.fullmatch(ident):
                    raise SemVerBumpError(f"invalid prerelease identifier {ident!r}")
            else:
                raise TypeError("prerelease identifiers must be int or str")
        if type(self.build) is not tuple:
            raise TypeError("build must be a tuple")
        for ident in self.build:
            if type(ident) is not str or not _ALNUM_ID_RE.fullmatch(ident):
                raise SemVerBumpError(f"invalid build identifier {ident!r}")

    @property
    def base(self) -> "SemVer":
        """The ``MAJOR.MINOR.PATCH`` core without pre-release or build data."""
        return SemVer(self.major, self.minor, self.patch)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _key(self) -> tuple[object, ...]:
        if not self.prerelease:
            pre: tuple[object, ...] = (1, ())
        else:
            pre = (0, tuple((0, i, "") if type(i) is int else (1, 0, i) for i in self.prerelease))
        return (self.major, self.minor, self.patch, pre)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() >= other._key()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(i) for i in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        if type(self.type) is not str or not re.fullmatch(r"[a-z]+", self.type):
            raise SemVerBumpError(f"invalid commit type {self.type!r}")
        if type(self.description) is not str or not self.description.strip():
            raise SemVerBumpError("commit description must be a non-empty string")
        if self.scope is not None and (
            type(self.scope) is not str or not re.fullmatch(r"[A-Za-z0-9_./-]+", self.scope)
        ):
            raise SemVerBumpError(f"invalid commit scope {self.scope!r}")
        if type(self.breaking) is not bool:
            raise TypeError("breaking must be a bool")

    @property
    def level(self) -> BumpLevel | None:
        """The release level this commit implies, or ``None`` for no release."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type)


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre_text = match.group("pre")
    pre: tuple[int | str, ...] = ()
    if pre_text is not None:
        idents = []
        for part in pre_text.split("."):
            if not _PRERELEASE_ID_RE.fullmatch(part):
                raise SemVerBumpError(f"invalid prerelease identifier {part!r}")
            idents.append(int(part) if _NUMERIC_ID_RE.fullmatch(part) else part)
        pre = tuple(idents)
    build_text = match.group("build")
    build = tuple(build_text.split(".")) if build_text is not None else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        pre,
        build,
    )


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse one Conventional Commits title such as ``feat(api)!: drop v1``."""
    if type(title) is not str:
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemVerBumpError(f"malformed conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type"),
        description=match.group("description"),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
    )


def parse_commit_titles(titles: Iterable[str]) -> tuple[ConventionalCommit, ...]:
    """Parse several titles, keeping input order.  A bare string is rejected."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    if not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str")
    return tuple(parse_commit_title(t) for t in titles)


def _check_prerelease_id(prerelease: object) -> str:
    if type(prerelease) is not str:
        raise TypeError(f"prerelease must be a str, not {type(prerelease).__name__}")
    if not _ALNUM_ID_RE.fullmatch(prerelease) or prerelease.isdigit():
        raise SemVerBumpError(f"invalid prerelease identifier {prerelease!r}")
    return prerelease


def next_version(
    current: str | SemVer,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> SemVer | None:
    """Return the version to release after ``current`` given commit ``titles``.

    ``None`` means no title implies a release.  See the module docstring for
    the bump and pre-release rules.
    """
    if type(current) is SemVer:
        version = current
    elif type(current) is str:
        version = parse_version(current)
    else:
        raise TypeError(f"current must be a str or SemVer, not {type(current).__name__}")
    pre_id = None if prerelease is None else _check_prerelease_id(prerelease)

    commits = parse_commit_titles(titles)
    levels = [c.level for c in commits if c.level is not None]
    if not levels:
        return None
    level = max(levels)

    if version.is_prerelease:
        # The pending base release already reserved its own bump; only a
        # change that goes beyond what that base covers moves it further.
        base = version.base
        if level is BumpLevel.MAJOR and (base.minor or base.patch):
            base = SemVer(base.major + 1, 0, 0)
        elif level is BumpLevel.MINOR and base.patch:
            base = SemVer(base.major, base.minor + 1, 0)
    elif level is BumpLevel.MAJOR:
        base = SemVer(version.major + 1, 0, 0)
    elif level is BumpLevel.MINOR:
        base = SemVer(version.major, version.minor + 1, 0)
    else:
        base = SemVer(version.major, version.minor, version.patch + 1)

    if pre_id is None:
        return base

    number = 1
    if (
        version.is_prerelease
        and version.base == base
        and len(version.prerelease) == 2
        and version.prerelease[0] == pre_id
        and type(version.prerelease[1]) is int
    ):
        number = version.prerelease[1] + 1
    return SemVer(base.major, base.minor, base.patch, (pre_id, number))
