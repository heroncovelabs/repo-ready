"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-184). Commit titles follow the
Conventional Commits header form ``type(scope)!: description``:

- a ``!`` before the colon marks a breaking change and bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- any other type (``docs``, ``chore``, ...) does not trigger a release.

The highest level across all titles wins, so the result does not depend on
the order of the titles. When ``prerelease`` is given, the next version is a
prerelease of the target release (``1.3.0-rc.1``); repeated prereleases of the
same target increment the trailing counter (``1.3.0-rc.2``). Build metadata
is never carried over. Every invalid input raises :class:`SemverBumpError`.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"^({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?$"
)
_PRERELEASE_ID_RE = re.compile(rf"^{_PRERELEASE_ID}$")
_BUILD_ID_RE = re.compile(rf"^{_BUILD_ID}$")
_LABEL_RE = re.compile(r"^[0-9]*[A-Za-z-][0-9A-Za-z-]*$")
_TITLE_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s](?:[^()]*[^()\s])?)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)$"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Construction validates every field."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            if not _is_count(getattr(self, name)):
                raise SemverBumpError(f"{name} must be a non-negative int, got {getattr(self, name)!r}")
        if not isinstance(self.prerelease, tuple) or not all(
            isinstance(part, str) and _PRERELEASE_ID_RE.fullmatch(part) for part in self.prerelease
        ):
            raise SemverBumpError(f"invalid prerelease identifiers: {self.prerelease!r}")
        if not isinstance(self.build, tuple) or not all(
            isinstance(part, str) and _BUILD_ID_RE.fullmatch(part) for part in self.build
        ):
            raise SemverBumpError(f"invalid build identifiers: {self.build!r}")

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

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease)
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit header."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def compare_versions(left: Version | str, right: Version | str) -> int:
    """Return -1, 0 or 1 comparing SemVer precedence of ``left`` and ``right``."""
    left_key = _coerce_version(left).precedence_key()
    right_key = _coerce_version(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort by SemVer precedence; equal precedence is ordered by build metadata."""
    parsed = [_coerce_version(item) for item in _require_iterable(versions, "versions")]
    return sorted(parsed, key=lambda version: (version.precedence_key(), version.build))


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a single-line ``type(scope)!: description`` commit title."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    stripped = title.strip()
    if "\n" in stripped or "\r" in stripped:
        raise SemverBumpError(f"commit title must be a single line: {title!r}")
    match = _TITLE_RE.fullmatch(stripped)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"].rstrip(),
    )


def bump_level(titles: Iterable[str], *, strict: bool = True) -> BumpLevel:
    """Return the highest bump level implied by ``titles``.

    With ``strict=False`` titles that are not conventional commits (merge
    commits, free-form messages) are ignored instead of raising.
    """
    level = BumpLevel.NONE
    for index, title in enumerate(_require_iterable(titles, "titles")):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError as exc:
            if strict or not isinstance(title, str):
                raise SemverBumpError(f"titles[{index}]: {exc}") from None
            continue
        level = max(level, commit.level)
    return level


def next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> Version:
    """Return the next version after ``current`` for the given commit titles.

    If no title triggers a release the current version is returned unchanged.
    A prerelease ``current`` is promoted to its own release when that release
    already covers the required bump (``1.0.0-rc.1`` + fix -> ``1.0.0``).
    """
    version = _coerce_version(current)
    if prerelease is not None and (not isinstance(prerelease, str) or not _LABEL_RE.fullmatch(prerelease)):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    level = bump_level(titles, strict=strict)
    if level is BumpLevel.NONE:
        return version

    target = _release_target(version, level)
    if prerelease is None:
        return target

    identifiers: tuple[str, ...] = (prerelease, "1")
    same_target = (version.major, version.minor, version.patch) == (target.major, target.minor, target.patch)
    if same_target and len(version.prerelease) == 2 and version.prerelease[0] == prerelease:
        counter = version.prerelease[1]
        if counter.isdigit():
            identifiers = (prerelease, str(int(counter) + 1))
    result = Version(target.major, target.minor, target.patch, identifiers)
    if compare_versions(result, version) <= 0:
        raise SemverBumpError(f"prerelease {str(result)!r} would not be greater than {str(version)!r}")
    return result


def _release_target(version: Version, level: BumpLevel) -> Version:
    """Return the release version that satisfies ``level`` after ``version``."""
    major, minor, patch = version.major, version.minor, version.patch
    if version.prerelease:
        # The pending release already carries the bump when its lower parts are zero.
        covered = {
            BumpLevel.MAJOR: minor == 0 and patch == 0,
            BumpLevel.MINOR: patch == 0,
            BumpLevel.PATCH: True,
        }[level]
        if covered:
            return Version(major, minor, patch)
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _coerce_version(value: Version | str) -> Version:
    if isinstance(value, Version):
        return value
    return parse_version(value)


def _require_iterable(value: object, name: str) -> Iterable:
    if isinstance(value, (str, bytes)):
        raise SemverBumpError(f"{name} must be an iterable of items, not a single {type(value).__name__}")
    try:
        return iter(value)  # type: ignore[call-overload]
    except TypeError:
        raise SemverBumpError(f"{name} must be iterable, got {type(value).__name__}") from None
