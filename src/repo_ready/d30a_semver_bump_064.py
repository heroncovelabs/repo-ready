"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Public API
----------

``parse_version(text)``
    Strictly parse a ``MAJOR.MINOR.PATCH[-pre][+build]`` string into a
    :class:`Version`.  Anything else raises :class:`ValueError`.

``parse_commit(title, body="")``
    Parse a Conventional Commit title (``type(scope)!: description``) into a
    :class:`ConventionalCommit`.  A ``BREAKING CHANGE:`` /
    ``BREAKING-CHANGE:`` footer in ``body`` marks the commit as breaking.

``compute_bump(current, commits, *, prerelease=None)``
    Return a :class:`BumpResult` with the bump level implied by the commits
    (``feat`` -> minor, ``fix``/``perf`` -> patch, breaking -> major, other
    types -> none) and the resulting version.

``sort_versions(versions)``
    Return versions ordered by SemVer precedence (ascending), independent of
    the input order.

Rules
-----
* No releasable commit (empty input or only ``docs``/``chore``/...): the
  current version is returned unchanged with level :attr:`BumpLevel.NONE`.
* Build metadata is ignored for precedence and dropped from the result.
* A pre-release ``current`` (e.g. ``2.0.0-rc.1``) is "graduated" when the
  bump does not need to move the core version: ``PATCH`` always, ``MINOR``
  when ``patch == 0`` and ``MAJOR`` when ``minor == patch == 0``.  Without a
  ``prerelease`` tag the result is the bare core (``2.0.0``); with one it is
  ``2.0.0-<tag>.<n+1>`` if the same tag was used, else ``2.0.0-<tag>.0``.
* Otherwise the core is bumped as usual and a new ``prerelease`` tag, if
  given, starts at ``<tag>.0``.
* Numeric components are limited to ``MAX_NUMERIC`` (2**63 - 1) so that
  every value stays a reasonable, safely convertible integer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence, Union

__all__ = [
    "MAX_NUMERIC",
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "Version",
    "compute_bump",
    "parse_commit",
    "parse_version",
    "sort_versions",
]

MAX_NUMERIC = 2**63 - 1
_MAX_NUMERIC_DIGITS = len(str(MAX_NUMERIC))

_NUMERIC_RE = r"0|[1-9][0-9]*"
_PRE_ID_RE = re.compile(r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)")
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC_RE})\.(?P<minor>{_NUMERIC_RE})\.(?P<patch>{_NUMERIC_RE})"
    rf"(?:-(?P<pre>{_PRE_ID_RE.pattern}(?:\.{_PRE_ID_RE.pattern})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": "
    r"(?P<desc>\S(?:[^\r\n]*\S)?)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


class BumpLevel(IntEnum):
    """How far a release moves the version; higher values win."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}


def _check_numeric(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    if value > MAX_NUMERIC:
        raise ValueError(f"{name} must be <= {MAX_NUMERIC}, got {value}")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if type(values) is not tuple:
        raise TypeError(f"{name} must be a tuple of str, not {type(values).__name__}")
    for item in values:
        if type(item) is not str:
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if not pattern.fullmatch(item):
            raise ValueError(f"invalid {name} identifier: {item!r}")
    return values


def _check_numeric_identifiers(values: tuple[str, ...]) -> None:
    for item in values:
        if item.isdigit() and len(item) > _MAX_NUMERIC_DIGITS:
            raise ValueError(f"numeric identifier too large: {item!r}")
        if item.isdigit() and int(item) > MAX_NUMERIC:
            raise ValueError(f"numeric identifier too large: {item!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version.  Validated on construction."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_numeric("major", self.major)
        _check_numeric("minor", self.minor)
        _check_numeric("patch", self.patch)
        pre = _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
        _check_numeric_identifiers(pre)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple[tuple[int, int, int], tuple[object, ...]]:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        if not self.prerelease:
            return (self.core, (1,))
        ids: list[tuple[int, object]] = []
        for item in self.prerelease:
            if item.isdigit():
                ids.append((0, int(item)))
            else:
                ids.append((1, item))
        return (self.core, (0, tuple(ids)))

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit.  Validated on construction."""

    type: str
    scope: str | None
    description: str
    breaking: bool = False

    def __post_init__(self) -> None:
        if type(self.type) is not str:
            raise TypeError(f"type must be str, not {type(self.type).__name__}")
        if not re.fullmatch(r"[a-z]+", self.type):
            raise ValueError(f"invalid commit type: {self.type!r}")
        if self.scope is not None:
            if type(self.scope) is not str:
                raise TypeError(f"scope must be str or None, not {type(self.scope).__name__}")
            if not re.fullmatch(r"[^()\r\n]+", self.scope):
                raise ValueError(f"invalid commit scope: {self.scope!r}")
        if type(self.description) is not str:
            raise TypeError(f"description must be str, not {type(self.description).__name__}")
        if not re.fullmatch(r"\S(?:[^\r\n]*\S)?", self.description):
            raise ValueError(f"invalid commit description: {self.description!r}")
        if type(self.breaking) is not bool:
            raise TypeError(f"breaking must be bool, not {type(self.breaking).__name__}")

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)

    @property
    def header(self) -> str:
        scope = f"({self.scope})" if self.scope is not None else ""
        bang = "!" if self.breaking else ""
        return f"{self.type}{scope}{bang}: {self.description}"


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`compute_bump`."""

    level: BumpLevel
    version: Version
    contributing: tuple[str, ...] = field(default=())


CurrentLike = Union[str, Version]
CommitLike = Union[str, ConventionalCommit]


def parse_version(text: str) -> Version:
    """Strictly parse a SemVer 2.0.0 string."""
    if type(text) is not str:
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
    pre = tuple(match.group("pre").split(".")) if match.group("pre") else ()
    build = tuple(match.group("build").split(".")) if match.group("build") else ()
    numbers = [int(match.group(name)) if len(match.group(name)) <= _MAX_NUMERIC_DIGITS else None
               for name in ("major", "minor", "patch")]
    if any(number is None or number > MAX_NUMERIC for number in numbers):
        raise ValueError(f"numeric component too large in {text!r}")
    _check_numeric_identifiers(pre)
    return Version(numbers[0], numbers[1], numbers[2], pre, build)  # type: ignore[arg-type]


def parse_commit(title: str, body: str = "") -> ConventionalCommit:
    """Parse a Conventional Commit title; ``body`` supplies breaking footers."""
    if type(title) is not str:
        raise TypeError(f"title must be str, not {type(title).__name__}")
    if type(body) is not str:
        raise TypeError(f"body must be str, not {type(body).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"not a Conventional Commit title: {title!r}")
    breaking = match.group("bang") is not None or _BREAKING_FOOTER_RE.search(body) is not None
    return ConventionalCommit(
        type=match.group("type"),
        scope=match.group("scope"),
        description=match.group("desc"),
        breaking=breaking,
    )


def _as_version(value: object) -> Version:
    if isinstance(value, Version):
        return value
    if type(value) is str:
        return parse_version(value)
    raise TypeError(f"expected Version or str, not {type(value).__name__}")


def _as_commit(value: object) -> ConventionalCommit:
    if isinstance(value, ConventionalCommit):
        return value
    if type(value) is str:
        return parse_commit(value)
    raise TypeError(f"expected ConventionalCommit or str, not {type(value).__name__}")


def _check_sequence(name: str, value: object) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, not {type(value).__name__}")
    return value


def _check_prerelease_tag(tag: object) -> str | None:
    if tag is None:
        return None
    if type(tag) is not str:
        raise TypeError(f"prerelease must be str or None, not {type(tag).__name__}")
    if not _PRE_ID_RE.fullmatch(tag) or tag.isdigit():
        raise ValueError(f"invalid prerelease tag: {tag!r}")
    return tag


def _graduates(current: Version, level: BumpLevel) -> bool:
    """True when a pre-release already carries the core version the bump implies."""
    if not current.prerelease:
        return False
    if level == BumpLevel.PATCH:
        return True
    if level == BumpLevel.MINOR:
        return current.patch == 0
    return current.minor == 0 and current.patch == 0


def _bump_core(core: tuple[int, int, int], level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if level == BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level == BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _next_version(current: Version, level: BumpLevel, tag: str | None) -> Version:
    keep_core = _graduates(current, level)
    if keep_core:
        core = current.core
    else:
        major, minor, patch = _bump_core(current.core, level)
        for number in (major, minor, patch):
            if number > MAX_NUMERIC:
                raise ValueError(f"version component would exceed {MAX_NUMERIC}")
        core = (major, minor, patch)

    if tag is None:
        return Version(core[0], core[1], core[2])

    counter = 0
    if keep_core and len(current.prerelease) == 2 and current.prerelease[0] == tag:
        previous = current.prerelease[1]
        if previous.isdigit():
            counter = int(previous) + 1
            if counter > MAX_NUMERIC:
                raise ValueError(f"prerelease counter would exceed {MAX_NUMERIC}")
    return Version(core[0], core[1], core[2], (tag, str(counter)))


def compute_bump(
    current: CurrentLike,
    commits: Sequence[CommitLike],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version implied by ``commits`` after ``current``.

    Order of ``commits`` does not affect the result; contributing headers are
    returned sorted.  Raises :class:`TypeError` for wrong types and
    :class:`ValueError` for malformed versions, titles or tags.
    """
    version = _as_version(current)
    items = [_as_commit(item) for item in _check_sequence("commits", commits)]
    tag = _check_prerelease_tag(prerelease)

    level = BumpLevel.NONE
    contributing: list[str] = []
    for commit in items:
        commit_level = commit.level
        if commit_level > BumpLevel.NONE:
            contributing.append(commit.header)
        if commit_level > level:
            level = commit_level

    if level == BumpLevel.NONE:
        return BumpResult(BumpLevel.NONE, version, ())
    return BumpResult(level, _next_version(version, level, tag), tuple(sorted(contributing)))


def sort_versions(versions: Sequence[CurrentLike]) -> tuple[Version, ...]:
    """Return versions in ascending SemVer precedence.

    Ties (only possible through build metadata) are broken by the full
    version string, so the output is fully deterministic.
    """
    items = [_as_version(item) for item in _check_sequence("versions", versions)]
    return tuple(sorted(items, key=lambda v: (v.precedence_key(), str(v))))
