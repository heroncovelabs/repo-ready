"""Compute the next SemVer 2.0.0 version from conventional commit titles.

The module is stdlib-only and deterministic.  The public entry points are:

- :func:`parse_version` / :class:`SemVer` - strict SemVer 2.0.0 parsing,
  formatting and precedence ordering (build metadata is ignored for
  precedence, as the specification requires);
- :func:`parse_commit_title` / :class:`ConventionalCommit` - parse one
  Conventional Commits title (``type(scope)!: description``);
- :func:`bump_level_for` - the highest bump level implied by a set of titles;
- :func:`next_version` - the next version for a current version and a set of
  titles, optionally as a pre-release (``1.3.0-rc.1``).

Bump rules
----------
- ``type!:`` or a ``!`` after the scope is a breaking change: ``MAJOR``.
- ``feat``: ``MINOR``.  ``fix`` and ``perf``: ``PATCH``.
- Any other well-formed type (``docs``, ``chore``, ...): ``NONE``.
- The overall level is the highest level among the titles; order never matters.

Pre-release handling
--------------------
- If the current version is a pre-release, its core already anticipates the
  change: a ``PATCH`` level finalises the same core, a ``MINOR`` level keeps
  the core when the patch number is ``0``, and a ``MAJOR`` level keeps it when
  minor and patch are both ``0``.  Otherwise the core is bumped normally.
- With ``prerelease="rc"`` the result is ``<core>-rc.1``.  When the current
  version is already ``<core>-rc.N`` and the core is unchanged, the counter is
  incremented to ``<core>-rc.N+1``.

Errors: a value of the wrong Python type raises :class:`TypeError`; a value of
the right type that is malformed raises :class:`SemverBumpError`, which is a
subclass of :class:`ValueError`.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "SemverBumpError",
    "bump_level_for",
    "next_version",
    "parse_commit_title",
    "parse_commit_titles",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised for a malformed version string, commit title or pre-release label."""


class BumpLevel(enum.IntEnum):
    """How much a set of changes moves the version; higher means larger."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


# SemVer 2.0.0 grammar, written with explicit ASCII classes ([0-9]) so that
# Unicode digits are rejected.  Always used with fullmatch().
_NUMERIC_PART = r"0|[1-9][0-9]*"
_PRE_ID = rf"(?:{_NUMERIC_PART}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC_PART})\.(?P<minor>{_NUMERIC_PART})\.(?P<patch>{_NUMERIC_PART})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRE_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<desc>[^\r\n]+)"
)


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be >= 0, got {value}")
    return value


def _pre_id_key(identifier: str) -> tuple[int, Union[int, str]]:
    # Numeric identifiers compare numerically and rank below alphanumeric ones.
    if identifier.isdigit():
        return (0, int(identifier))
    return (1, identifier)


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version.

    ``prerelease`` and ``build`` hold identifiers without the leading ``-``/``+``.
    Build metadata is excluded from equality and ordering.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        _check_int(self.major, "major")
        _check_int(self.minor, "minor")
        _check_int(self.patch, "patch")
        for name, group in (("prerelease", self.prerelease), ("build", self.build)):
            if not isinstance(group, tuple):
                raise TypeError(f"{name} must be a tuple of str, not {type(group).__name__}")
            for item in group:
                _check_str(item, f"{name} identifier")
        for item in self.prerelease:
            if not _valid_pre_identifier(item):
                raise SemverBumpError(f"invalid pre-release identifier: {item!r}")
        for item in self.build:
            if not re.fullmatch(_BUILD_ID, item):
                raise SemverBumpError(f"invalid build identifier: {item!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def core_version(self) -> "SemVer":
        """Return this version without pre-release or build metadata."""
        return SemVer(self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _key(self) -> tuple[int, int, int, int, tuple[tuple[int, Union[int, str]], ...]]:
        # A release without pre-release identifiers sorts above any pre-release.
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        return (
            self.major,
            self.minor,
            self.patch,
            0,
            tuple(_pre_id_key(item) for item in self.prerelease),
        )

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


def _valid_pre_identifier(item: str) -> bool:
    if not re.fullmatch(_PRE_ID, item):
        return False
    # Numeric identifiers must not have leading zeros.
    return not (item.isdigit() and len(item) > 1 and item[0] == "0")


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``.

    A leading ``v`` and surrounding whitespace are rejected.
    """
    _check_str(text, "version")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed Conventional Commits title."""

    title: str
    type: str
    scope: Optional[str]
    description: str
    breaking: bool

    def __post_init__(self) -> None:
        _check_str(self.title, "title")
        _check_str(self.type, "type")
        if self.scope is not None:
            _check_str(self.scope, "scope")
        _check_str(self.description, "description")
        if not isinstance(self.breaking, bool):
            raise TypeError(f"breaking must be a bool, not {type(self.breaking).__name__}")

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type == "feat":
            return BumpLevel.MINOR
        if self.type in ("fix", "perf"):
            return BumpLevel.PATCH
        return BumpLevel.NONE


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse one title such as ``"feat(api)!: drop v1 endpoints"``.

    The type is case-folded to lower case.  The title must be a single line
    with no surrounding whitespace, and the description must be non-blank.
    """
    _check_str(title, "title")
    if title != title.strip():
        raise SemverBumpError(f"title has surrounding whitespace: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    if scope is not None and (not scope.strip() or scope != scope.strip()):
        raise SemverBumpError(f"invalid scope in title: {title!r}")
    desc = match.group("desc")
    if not desc.strip() or desc != desc.strip():
        raise SemverBumpError(f"invalid description in title: {title!r}")
    return ConventionalCommit(
        title=title,
        type=match.group("type").lower(),
        scope=scope,
        description=desc,
        breaking=match.group("bang") is not None,
    )


def _check_titles(titles: object) -> Sequence[object]:
    if isinstance(titles, (str, bytes, bytearray)) or not isinstance(titles, (list, tuple)):
        raise TypeError(
            f"titles must be a list or tuple of str, not {type(titles).__name__}"
        )
    return titles


def parse_commit_titles(titles: object) -> tuple[ConventionalCommit, ...]:
    """Parse every title, preserving input order.  An empty input gives ``()``."""
    items = _check_titles(titles)
    commits: list[ConventionalCommit] = []
    for index, item in enumerate(items):
        try:
            commits.append(parse_commit_title(item))
        except SemverBumpError as exc:
            raise SemverBumpError(f"titles[{index}]: {exc}") from None
    return tuple(commits)


def bump_level_for(titles: object) -> BumpLevel:
    """Return the highest :class:`BumpLevel` implied by ``titles``."""
    commits = parse_commit_titles(titles)
    return max((commit.level for commit in commits), default=BumpLevel.NONE)


def _bump_core(core: tuple[int, int, int], level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if level is BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _prerelease_core(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    # The pending pre-release already anticipates the change; see module docs.
    major, minor, patch = current.core
    if level is BumpLevel.PATCH:
        return current.core
    if level is BumpLevel.MINOR and patch == 0:
        return current.core
    if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
        return current.core
    return _bump_core(current.core, level)


def next_version(
    current: object,
    titles: object,
    *,
    prerelease: Optional[str] = None,
) -> Optional[SemVer]:
    """Return the next version for ``current`` given commit ``titles``.

    ``current`` is a :class:`SemVer` or a SemVer string.  ``titles`` is a list
    or tuple of conventional commit titles.  ``prerelease`` is an optional
    label such as ``"rc"`` (letters, digits and hyphens, starting with a letter).

    Returns ``None`` when there is nothing to release: the titles imply no
    bump, or they are empty.
    """
    base = current if isinstance(current, SemVer) else parse_version(current)
    commits = parse_commit_titles(titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if prerelease is not None:
        label = _check_str(prerelease, "prerelease")
        if not _PRE_LABEL_RE.fullmatch(label):
            raise SemverBumpError(f"invalid pre-release label: {label!r}")
    if level is BumpLevel.NONE:
        return None

    if base.prerelease:
        target = _prerelease_core(base, level)
    else:
        target = _bump_core(base.core, level)

    if prerelease is None:
        return SemVer(*target)

    if (
        base.prerelease
        and target == base.core
        and len(base.prerelease) == 2
        and base.prerelease[0] == label
        and base.prerelease[1].isdigit()
    ):
        return SemVer(*target, prerelease=(label, str(int(base.prerelease[1]) + 1)))
    return SemVer(*target, prerelease=(label, "1"))
