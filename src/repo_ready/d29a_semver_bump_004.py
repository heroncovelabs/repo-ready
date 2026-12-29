"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The main entry points are:

- :func:`parse_version` / :class:`Version`: strict SemVer 2.0.0 parsing with
  prerelease and build metadata. Numeric components are bounded by
  :data:`MAX_COMPONENT`.
- :func:`parse_commit_title` / :class:`ConventionalCommit`: strict
  ``type(scope)!: description`` titles. Only the first line is considered.
- :func:`bump_level_for_titles`: the highest :class:`BumpLevel` implied by a
  batch of titles (``feat`` -> minor, ``fix``/``perf`` -> patch, any ``!``
  marker -> major, everything else -> none).
- :func:`next_version` / :func:`semver_bump`: the release that follows
  ``current``. ``None`` / ``semver_bump`` returning ``None`` means no commit
  warrants a release.

Prerelease rules:

- ``prerelease=None`` on a stable version releases the bumped core.
- ``prerelease="rc"`` on a stable version bumps the core and starts ``rc.1``.
- ``prerelease="rc"`` on ``X.Y.Z-rc.N`` (same identifier, no core change)
  increments to ``rc.N+1``.
- A prerelease with ``prerelease=None`` is finalised: the release is its core,
  except that a major-level change is still applied when the core is not
  already ``X.0.0``.

Errors: wrong argument types raise :class:`TypeError`; malformed values raise
:class:`VersionError` or :class:`CommitParseError`, both subclasses of
:class:`SemverBumpError` (itself a :class:`ValueError`).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from collections.abc import Iterable

__all__ = [
    "MAX_COMPONENT",
    "BumpLevel",
    "CommitParseError",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "VersionError",
    "bump_level_for_titles",
    "bump_level_for_commit",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
]

MAX_COMPONENT = 2**63 - 1

_NUMERIC_RE = r"0|[1-9][0-9]*"
_IDENT_RE = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC_RE})\.(?P<minor>{_NUMERIC_RE})\.(?P<patch>{_NUMERIC_RE})"
    rf"(?:-(?P<pre>{_IDENT_RE}(?:\.{_IDENT_RE})*))?"
    rf"(?:\+(?P<build>{_IDENT_RE}(?:\.{_IDENT_RE})*))?"
)
_IDENT_FULL_RE = re.compile(_IDENT_RE)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S(?:[^\r\n]*\S)?)"
)


class SemverBumpError(ValueError):
    """Base class for malformed versions and commit titles."""


class VersionError(SemverBumpError):
    """A version string or :class:`Version` value is malformed or out of range."""


class CommitParseError(SemverBumpError):
    """A commit title is not a valid conventional commit."""


class BumpLevel(enum.IntEnum):
    """How much a set of changes moves the version. Higher wins."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``prerelease``/``build`` are tuples of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if not 0 <= value <= MAX_COMPONENT:
                raise VersionError(f"{name} out of range 0..{MAX_COMPONENT}: {value}")
        for name, idents in (("prerelease", self.prerelease), ("build", self.build)):
            if type(idents) is not tuple:
                raise TypeError(f"{name} must be a tuple of str, not {type(idents).__name__}")
            for ident in idents:
                if type(ident) is not str:
                    raise TypeError(f"{name} identifiers must be str, not {type(ident).__name__}")
                if not _IDENT_FULL_RE.fullmatch(ident):
                    raise VersionError(f"invalid {name} identifier: {ident!r}")
                if name == "prerelease" and ident.isdigit() and len(ident) > 1 and ident[0] == "0":
                    raise VersionError(f"numeric prerelease identifier has leading zero: {ident!r}")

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


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if type(text) is not str:
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise VersionError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    numbers = []
    for name in ("major", "minor", "patch"):
        digits = match.group(name)
        if len(digits) > len(str(MAX_COMPONENT)):
            raise VersionError(f"{name} component out of range: {digits[:20]}...")
        value = int(digits)
        if value > MAX_COMPONENT:
            raise VersionError(f"{name} component out of range 0..{MAX_COMPONENT}: {digits}")
        numbers.append(value)
    for ident in (pre.split(".") if pre else []):
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise VersionError(f"numeric prerelease identifier has leading zero: {ident!r}")
    return Version(
        numbers[0],
        numbers[1],
        numbers[2],
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def _ident_key(ident: str) -> tuple[int, int, str]:
    """Sort key for one prerelease identifier (SemVer section 11.4)."""
    if ident.isdigit():
        return (0, len(ident), ident)
    return (1, 0, ident)


def compare_versions(left: Version, right: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence. Build metadata is ignored."""
    if type(left) is not Version:
        raise TypeError(f"left must be Version, not {type(left).__name__}")
    if type(right) is not Version:
        raise TypeError(f"right must be Version, not {type(right).__name__}")
    if left.core != right.core:
        return -1 if left.core < right.core else 1
    if not left.prerelease and not right.prerelease:
        return 0
    if not left.prerelease:
        return 1
    if not right.prerelease:
        return -1
    for a, b in zip(left.prerelease, right.prerelease):
        ka, kb = _ident_key(a), _ident_key(b)
        if ka != kb:
            return -1 if ka < kb else 1
    if len(left.prerelease) == len(right.prerelease):
        return 0
    return -1 if len(left.prerelease) < len(right.prerelease) else 1


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        if type(self.type) is not str or not re.fullmatch(r"[a-z]+", self.type):
            raise CommitParseError(f"invalid commit type: {self.type!r}")
        if type(self.description) is not str or not self.description or self.description != self.description.strip():
            raise CommitParseError(f"invalid commit description: {self.description!r}")
        if self.scope is not None:
            if type(self.scope) is not str or not self.scope or re.search(r"[()\r\n]", self.scope):
                raise CommitParseError(f"invalid commit scope: {self.scope!r}")
        if type(self.breaking) is not bool:
            raise TypeError(f"breaking must be bool, not {type(self.breaking).__name__}")


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse ``type(scope)!: description`` from the first line of a commit title."""
    if type(title) is not str:
        raise TypeError(f"title must be str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitParseError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type"),
        description=match.group("desc"),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
    )


_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def bump_level_for_commit(commit: object) -> BumpLevel:
    """Return the bump implied by one :class:`ConventionalCommit`."""
    if type(commit) is not ConventionalCommit:
        raise TypeError(f"commit must be ConventionalCommit, not {type(commit).__name__}")
    if commit.breaking:
        return BumpLevel.MAJOR
    return _TYPE_LEVELS.get(commit.type, BumpLevel.NONE)


def bump_level_for_titles(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump across ``titles``. Empty input gives ``NONE``.

    Every title is validated; one malformed title raises :class:`CommitParseError`.
    """
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not a single string")
    level = BumpLevel.NONE
    for title in titles:
        level = max(level, bump_level_for_commit(parse_commit_title(title)))
    return level


def _target_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if current.prerelease:
        # A prerelease already implies its pending core; only a major change
        # beyond an X.0.0 core needs a further bump.
        if level is not BumpLevel.MAJOR or (minor == 0 and patch == 0):
            return current.core
    if level is BumpLevel.MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level is BumpLevel.MINOR:
        minor, patch = minor + 1, 0
    elif level is BumpLevel.PATCH:
        patch += 1
    else:
        return current.core
    if major > MAX_COMPONENT or minor > MAX_COMPONENT or patch > MAX_COMPONENT:
        raise VersionError(f"version component would exceed {MAX_COMPONENT}")
    return major, minor, patch


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version | None:
    """Return the version released after ``current`` for the commit ``titles``.

    ``None`` means no commit warrants a release. See the module docstring for
    the prerelease rules.
    """
    version = parse_version(current) if isinstance(current, str) else current
    if type(version) is not Version:
        raise TypeError(f"current must be str or Version, not {type(version).__name__}")
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError(f"prerelease must be str or None, not {type(prerelease).__name__}")
        if not _IDENT_FULL_RE.fullmatch(prerelease) or (prerelease.isdigit() and prerelease[0] == "0" and len(prerelease) > 1):
            raise VersionError(f"invalid prerelease identifier: {prerelease!r}")
    level = bump_level_for_titles(titles)

    if prerelease is None:
        if version.prerelease:
            major, minor, patch = _target_core(version, level)
            return Version(major, minor, patch)
        if level is BumpLevel.NONE:
            return None
        major, minor, patch = _target_core(version, level)
        return Version(major, minor, patch)

    if version.prerelease:
        core = _target_core(version, level)
        same_line = (
            core == version.core
            and len(version.prerelease) == 2
            and version.prerelease[0] == prerelease
            and version.prerelease[1].isdigit()
        )
        if same_line:
            counter = int(version.prerelease[1]) + 1
            if counter > MAX_COMPONENT:
                raise VersionError(f"prerelease counter would exceed {MAX_COMPONENT}")
            return Version(*core, prerelease=(prerelease, str(counter)))
        return Version(*core, prerelease=(prerelease, "1"))

    if level is BumpLevel.NONE:
        return None
    major, minor, patch = _target_core(version, level)
    return Version(major, minor, patch, prerelease=(prerelease, "1"))


def semver_bump(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> str | None:
    """Return the next version as a string, or ``None`` when nothing is releasable."""
    result = next_version(current, titles, prerelease)
    return None if result is None else str(result)
