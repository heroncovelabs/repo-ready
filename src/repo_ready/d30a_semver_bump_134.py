"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-134). The public API:

- ``Version``: a validated SemVer 2.0.0 version with precedence ordering.
- ``parse_version``: strict parser for ``MAJOR.MINOR.PATCH[-PRE][+BUILD]``.
- ``Commit`` / ``parse_commit_title``: strict parser for single-line
  conventional commit titles, ``type(scope)!: description``.
- ``BumpLevel``: ``NONE < PATCH < MINOR < MAJOR``.
- ``bump_level``: the highest level implied by a sequence of titles.
  ``!`` means MAJOR, ``feat`` means MINOR, ``fix``/``perf`` mean PATCH and any
  other type means NONE.
- ``next_version``: apply the commits to a current version, optionally as a
  prerelease (``rc`` -> ``1.3.0-rc.1``, then ``1.3.0-rc.2``, ...).
- ``sort_versions``: deterministic ascending sort by SemVer precedence, with
  build metadata as a final tie-breaker.

Prerelease rules: a current prerelease ``X.Y.Z-pre`` already reserves
``X.Y.Z``, so a bump only moves the base when the reserved version is too
small for the level (e.g. MINOR on ``1.3.0-rc.1`` keeps ``1.3.0`` while MAJOR
moves to ``2.0.0``). Build metadata is always dropped. When no commit warrants
a release the current version is returned unchanged. Invalid input raises
``ValueError`` (or ``TypeError`` for wrong types).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "Commit",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_IDENT = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_PRE_IDENT_RE = re.compile(_PRE_IDENT)
_BUILD_IDENT_RE = re.compile(_BUILD_IDENT)

# Description characters: no control characters or line separators, and no
# whitespace at either end.
_NOT_TEXT = r"\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_TEXT_CHAR = rf"[^{_NOT_TEXT}]"
_EDGE_CHAR = rf"[^\s{_NOT_TEXT}]"
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_EDGE_CHAR}(?:{_TEXT_CHAR}*{_EDGE_CHAR})?)"
)

_TYPE_LEVELS = {"feat": "MINOR", "fix": "PATCH", "perf": "PATCH"}


class BumpLevel(enum.IntEnum):
    """Size of a version increment, ordered from smallest to largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"invalid {name} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Equality is structural; use ``precedence_key``
    (or ``sort_versions``) for SemVer ordering."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            _check_number(name, getattr(self, name))
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build ignored)."""
        if not self.prerelease:
            pre_key: tuple = (1,)
        else:
            pre_key = (
                0,
                tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in self.prerelease),
            )
        return (self.major, self.minor, self.patch, pre_key)


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return BumpLevel[_TYPE_LEVELS.get(self.type, "NONE")]


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``commits`` keeps the input order."""

    current: Version
    version: Version
    level: BumpLevel
    commits: tuple[Commit, ...]

    @property
    def changed(self) -> bool:
        return self.version != self.current


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> Commit:
    """Parse a single-line conventional commit title such as ``feat(api)!: x``."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"invalid conventional commit title: {title!r}")
    return Commit(
        type=match.group("type"),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _parse_titles(titles: Iterable[str]) -> tuple[Commit, ...]:
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    commits = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"commit {index}: {exc}") from None
    return tuple(commits)


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the largest bump implied by ``titles`` (``NONE`` when empty)."""
    return max((commit.level for commit in _parse_titles(titles)), default=BumpLevel.NONE)


def _parse_label(label: str) -> tuple[str, ...]:
    if not isinstance(label, str):
        raise TypeError("prerelease label must be a string")
    parts = tuple(label.split("."))
    if not all(_PRE_IDENT_RE.fullmatch(part) for part in parts):
        raise ValueError(f"invalid prerelease label: {label!r}")
    return parts


def _bump_base(current: Version, level: BumpLevel) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        # The prerelease already reserves MAJOR.MINOR.PATCH; only move it
        # when the reserved version is smaller than the level requires.
        if level is BumpLevel.MAJOR and (minor, patch) != (0, 0):
            return Version(major + 1, 0, 0)
        if level is BumpLevel.MINOR and patch != 0:
            return Version(major, minor + 1, 0)
        return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the version that follows ``current`` given commit ``titles``.

    With ``prerelease`` (e.g. ``"rc"`` or ``"beta"``) the result is a
    prerelease of the bumped version; repeating the same label on a matching
    prerelease increments its trailing counter. A label that would sort
    below ``current`` raises ``ValueError``.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a Version or a version string")
    label = None if prerelease is None else _parse_label(prerelease)
    commits = _parse_titles(titles)
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, current, level, commits)

    base = _bump_base(current, level)
    if label is None:
        return BumpResult(current, base, level, commits)

    same_base = (current.major, current.minor, current.patch) == (
        base.major,
        base.minor,
        base.patch,
    )
    pre = current.prerelease
    if same_base and pre[:-1] == label and pre[-1:] and pre[-1].isdigit():
        counter = str(int(pre[-1]) + 1)
    else:
        counter = "1"
    candidate = Version(base.major, base.minor, base.patch, label + (counter,))
    if candidate.precedence_key <= current.precedence_key:
        raise ValueError(f"prerelease {candidate} would not be greater than {current}")
    return BumpResult(current, candidate, level, commits)


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort versions ascending by SemVer precedence, ties broken by build."""
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable, not a single string")
    parsed = []
    for index, item in enumerate(versions):
        if isinstance(item, Version):
            parsed.append(item)
            continue
        try:
            parsed.append(parse_version(item))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"version {index}: {exc}") from None
    return sorted(parsed, key=lambda v: (v.precedence_key, v.build))
