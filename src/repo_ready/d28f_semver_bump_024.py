"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-024). The public API:

- ``Version``: a validated, immutable SemVer 2.0.0 version with ``parse`` and
  ``precedence_key`` helpers. Build metadata is kept but never affects
  precedence and is dropped by every bump.
- ``parse_commit_title``: parse ``type(scope)!: description`` into a
  ``CommitTitle``. Types are case-insensitive and normalised to lower case.
- ``classify_commit`` / ``determine_bump``: map titles to a ``BumpLevel``.
  ``!`` (or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` title) is MAJOR,
  ``feat`` is MINOR, ``fix`` and ``perf`` are PATCH, anything else is NONE.
- ``apply_bump``: bump a version by a level, optionally into a prerelease
  channel such as ``rc`` (``1.2.0-rc.1`` -> ``1.2.0-rc.2``).
- ``bump_version``: the end-to-end helper returning a ``BumpResult``.
- ``compare_versions`` / ``sort_versions``: SemVer precedence ordering.

Prerelease rules follow the usual "finish the pending release" convention: a
prerelease whose core already covers the requested level is promoted rather
than bumped again (``2.0.0-rc.1`` + MINOR -> ``2.0.0``). A result that would
not have higher precedence than the current version raises ``ValueError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitTitle",
    "Version",
    "apply_bump",
    "bump_version",
    "classify_commit",
    "compare_versions",
    "determine_bump",
    "parse_commit_title",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"^(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?$"
)
_PRERELEASE_ID_RE = re.compile(rf"^{_PRERELEASE_ID}$")
_BUILD_ID_RE = re.compile(rf"^{_BUILD_ID}$")
_CHANNEL_RE = re.compile(r"^[0-9]*[A-Za-z-][0-9A-Za-z-]*$")
_COMMIT_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s](?:[^()]*[^()\s])?)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)$"
)
_BREAKING_PREFIXES = ("BREAKING CHANGE: ", "BREAKING-CHANGE: ")
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class BumpLevel(enum.IntEnum):
    """How far a version must move; ordered so ``max`` picks the strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_identifiers(
    name: str, values: object, pattern: re.Pattern[str]
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of str")
    for value in values:
        if not isinstance(value, str) or not pattern.match(value):
            raise ValueError(f"invalid {name} identifier: {value!r}")
    return values


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``==`` compares all fields, including build."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-PRE][+BUILD]`` string."""
        if not isinstance(text, str):
            raise TypeError(f"version must be a str, got {type(text).__name__}")
        match = _SEMVER_RE.match(text)
        if match is None:
            raise ValueError(f"not a SemVer 2.0.0 version: {text!r}")
        prerelease = match.group("prerelease")
        build = match.group("build")
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        prerelease = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, prerelease)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``bump_version``; ``skipped`` lists non-conventional titles."""

    current: Version
    next: Version
    level: BumpLevel
    skipped: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _coerce_version(value: Version | str) -> Version:
    if isinstance(value, Version):
        return value
    return Version.parse(value)


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; raise ``ValueError`` if malformed."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    text = title.strip()
    if not text:
        raise ValueError("commit title is empty")
    if "\n" in text or "\r" in text:
        raise ValueError(f"commit title must be a single line: {title!r}")
    for prefix in _BREAKING_PREFIXES:
        if text.startswith(prefix) and text[len(prefix) :].strip():
            return CommitTitle(
                type=prefix[:-2].lower(),
                description=text[len(prefix) :].strip(),
                breaking=True,
            )
    match = _COMMIT_RE.match(text)
    if match is None:
        raise ValueError(f"not a conventional commit title: {title!r}")
    return CommitTitle(
        type=match.group("type").lower(),
        description=match.group("description"),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
    )


def classify_commit(commit: CommitTitle | str) -> BumpLevel:
    """Return the bump level a single commit title calls for."""
    if isinstance(commit, str):
        commit = parse_commit_title(commit)
    elif not isinstance(commit, CommitTitle):
        raise TypeError(
            f"commit must be a CommitTitle or str, got {type(commit).__name__}"
        )
    if commit.breaking:
        return BumpLevel.MAJOR
    if commit.type in _MINOR_TYPES:
        return BumpLevel.MINOR
    if commit.type in _PATCH_TYPES:
        return BumpLevel.PATCH
    return BumpLevel.NONE


def _scan_titles(
    titles: Iterable[str], strict: bool
) -> tuple[BumpLevel, tuple[str, ...]]:
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    level = BumpLevel.NONE
    skipped: list[str] = []
    for title in titles:
        try:
            level = max(level, classify_commit(title))
        except ValueError:
            if strict:
                raise
            skipped.append(title)
    return level, tuple(skipped)


def determine_bump(titles: Iterable[str], *, strict: bool = True) -> BumpLevel:
    """Return the strongest bump level across ``titles`` (NONE when empty).

    With ``strict=False`` malformed titles are ignored instead of raising
    ``ValueError``; non-string entries always raise ``TypeError``.
    """
    return _scan_titles(titles, strict)[0]


def _release_core(version: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = version.major, version.minor, version.patch
    pending = version.is_prerelease
    if level is BumpLevel.MAJOR:
        if pending and minor == 0 and patch == 0:
            return major, 0, 0
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        if pending and patch == 0:
            return major, minor, 0
        return major, minor + 1, 0
    if pending:
        return major, minor, patch
    return major, minor, patch + 1


def apply_bump(
    current: Version | str, level: BumpLevel, *, prerelease: str | None = None
) -> Version:
    """Bump ``current`` by ``level``, optionally into a ``prerelease`` channel.

    ``BumpLevel.NONE`` returns ``current`` unchanged. With a channel such as
    ``"rc"`` the result is ``<core>-rc.N``: ``N`` increments when ``current``
    is already ``<core>-rc.N``, otherwise it starts at 1.
    """
    version = _coerce_version(current)
    if not isinstance(level, BumpLevel):
        raise TypeError(f"level must be a BumpLevel, got {type(level).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a str or None")
        if not _CHANNEL_RE.match(prerelease):
            raise ValueError(f"invalid prerelease channel: {prerelease!r}")
    if level is BumpLevel.NONE:
        return version

    core = _release_core(version, level)
    if prerelease is None:
        result = Version(*core)
    else:
        counter = 1
        same_core = (version.major, version.minor, version.patch) == core
        pre = version.prerelease
        if same_core and len(pre) == 2 and pre[0] == prerelease and pre[1].isdigit():
            counter = int(pre[1]) + 1
        result = Version(*core, prerelease=(prerelease, str(counter)))

    if compare_versions(result, version) <= 0:
        raise ValueError(f"bump would not advance {version} (got {result})")
    return result


def bump_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Compute the next version of ``current`` from conventional commit titles."""
    version = _coerce_version(current)
    level, skipped = _scan_titles(titles, strict)
    return BumpResult(
        current=version,
        next=apply_bump(version, level, prerelease=prerelease),
        level=level,
        skipped=skipped,
    )


def compare_versions(left: Version | str, right: Version | str) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata ignored)."""
    a = _coerce_version(left).precedence_key()
    b = _coerce_version(right).precedence_key()
    return (a > b) - (a < b)


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort by SemVer precedence; equal-precedence ties break on the string."""
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable, not a single string")
    parsed = [_coerce_version(v) for v in versions]
    return sorted(parsed, key=lambda v: (v.precedence_key(), str(v)))
