"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-214).

- ``parse_version`` strictly parses ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``
  (no ``v`` prefix, no leading zeros, no surrounding whitespace).
- ``parse_commit_title`` strictly parses ``type(scope)!: description`` titles.
  Types are case-insensitive and must be one of ``KNOWN_TYPES``; ``!`` marks a
  breaking change.
- ``bump_level`` reduces a sequence of titles to the highest required bump:
  breaking -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch, anything
  else -> none. An empty sequence needs no bump.
- ``next_version`` applies that bump. A prerelease ``current`` is finalised to
  its own core version when that already covers the bump (``1.2.0-rc.1`` +
  ``fix`` -> ``1.2.0``). With a ``prerelease`` label the result is
  ``<core>-<label>.N``, where N continues an existing ``<label>.N`` counter on
  the same core and starts at 1 otherwise; a result that would not sort above
  ``current`` is rejected. Build metadata is dropped from bumped versions, and
  ``current`` is returned unchanged when no bump is needed.
- ``sort_versions`` orders versions by SemVer precedence, breaking ties between
  equal-precedence versions by their string form so the order is deterministic.
"""

from __future__ import annotations

import enum
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "KNOWN_TYPES",
    "BumpLevel",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: dict[str, BumpLevel] = {
    "build": BumpLevel.NONE,
    "chore": BumpLevel.NONE,
    "ci": BumpLevel.NONE,
    "docs": BumpLevel.NONE,
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "refactor": BumpLevel.NONE,
    "revert": BumpLevel.NONE,
    "style": BumpLevel.NONE,
    "test": BumpLevel.NONE,
}
KNOWN_TYPES: frozenset[str] = frozenset(_TYPE_LEVELS)

_NUMERIC_ID = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMERIC_ID}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"({_NUMERIC_ID})\.({_NUMERIC_ID})\.({_NUMERIC_ID})"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")

# Descriptions are printable text whose only whitespace is inner ASCII spaces
# (no tabs, newlines, control characters or Unicode line separators);
# ``parse_commit_title`` also rejects format characters such as U+200B.
_EDGE_CHAR = r"[^\s\x00-\x1f\x7f-\x9f]"
_TEXT_CHAR = rf"(?:{_EDGE_CHAR}| )"
_TITLE_RE = re.compile(
    r"([A-Za-z]+)"
    r"(?:\(([A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(!)?"
    rf": ({_EDGE_CHAR}(?:{_TEXT_CHAR}*{_EDGE_CHAR})?)"
)


def _check_identifiers(field: str, values: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{field} must be a tuple of strings")
    for value in values:
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise SemverBumpError(f"invalid {field} identifier: {value!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; equality includes build metadata."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field} must be an int")
            if value < 0:
                raise SemverBumpError(f"{field} must be non-negative")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)


@dataclass(frozen=True)
class ConventionalCommit:
    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS[self.type]


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid semantic version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a single-line conventional commit title."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    if any(unicodedata.category(char).startswith("C") for char in description):
        raise SemverBumpError(f"commit description has invisible characters: {title!r}")
    commit_type = commit_type.lower()
    if commit_type not in _TYPE_LEVELS:
        raise SemverBumpError(f"unknown commit type: {commit_type!r}")
    return ConventionalCommit(commit_type, scope, bang is not None, description)


def bump_level(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump required by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except (SemverBumpError, TypeError) as exc:
            raise type(exc)(f"titles[{index}]: {exc}") from None
        level = max(level, commit.level)
    return level


def _release_target(version: Version, level: BumpLevel) -> Version:
    if version.prerelease:
        if version.minor == 0 and version.patch == 0:
            implied = BumpLevel.MAJOR
        elif version.patch == 0:
            implied = BumpLevel.MINOR
        else:
            implied = BumpLevel.PATCH
        if level <= implied:
            return Version(version.major, version.minor, version.patch)
    if level is BumpLevel.MAJOR:
        return Version(version.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the version that should follow ``current`` given ``titles``."""
    version = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease label must be a string")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return version
    target = _release_target(version, level)
    if prerelease is None:
        return target

    counter = 1
    same_core = (version.major, version.minor, version.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    if (
        same_core
        and len(version.prerelease) == 2
        and version.prerelease[0] == prerelease
        and version.prerelease[1].isdigit()
    ):
        counter = int(version.prerelease[1]) + 1
    candidate = Version(target.major, target.minor, target.patch, (prerelease, str(counter)))
    if candidate.precedence_key() <= version.precedence_key():
        raise SemverBumpError(f"prerelease {candidate} would not be greater than {version}")
    return candidate


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort versions ascending by precedence, then by string form."""
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of Version objects")
    items = list(versions)
    for index, item in enumerate(items):
        if not isinstance(item, Version):
            raise TypeError(f"versions[{index}] must be a Version")
    return sorted(items, key=lambda item: (item.precedence_key(), str(item)))
