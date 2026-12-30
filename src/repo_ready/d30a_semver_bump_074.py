"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30a-074). ``next_version`` takes the current
version and an iterable of commit titles (``type(scope)!: description``) and
returns a ``BumpResult``:

- A ``!`` marker on any title is a breaking change and bumps MAJOR.
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH; the other known
  types (``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``,
  ``style``, ``test``) do not bump. Unknown types are rejected.
- No releasable commits (including no commits at all) leaves the version
  unchanged.
- Releasing from a prerelease graduates it: ``1.2.0-rc.1`` plus a ``feat``
  becomes ``1.2.0`` because that base already carries a MINOR bump, while a
  breaking change still moves it on to ``2.0.0``.
- Passing ``prerelease="rc"`` produces ``<target>-rc.1``, or increments the
  counter when the current version is already an ``rc`` prerelease of the
  same target (``1.2.0-rc.1`` -> ``1.2.0-rc.2``).

The next version never carries build metadata and must have higher precedence
than the current one; a request that would go backwards (for example
``1.2.0-rc.1`` -> ``1.2.0-beta.1``) raises ``ValueError``. Malformed input
raises ``ValueError`` and wrong types raise ``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "BumpResult",
    "CommitTitle",
    "Version",
    "bump_for",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_CORE_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?"
)
_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")
_PRERELEASE_ID_RE = re.compile(r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
# Any character that is neither whitespace (ASCII or Unicode) nor a control code.
_VISIBLE = r"[^\s\x00-\x1f\x7f-\x9f]"
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_VISIBLE}(?:(?:{_VISIBLE}| )*{_VISIBLE})?)"
)


class Bump(enum.IntEnum):
    """Release level implied by a change, ordered from smallest to largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS: dict[str, Bump] = {
    "build": Bump.NONE,
    "chore": Bump.NONE,
    "ci": Bump.NONE,
    "docs": Bump.NONE,
    "feat": Bump.MINOR,
    "fix": Bump.PATCH,
    "perf": Bump.PATCH,
    "refactor": Bump.NONE,
    "revert": Bump.NONE,
    "style": Bump.NONE,
    "test": Bump.NONE,
}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; equality is structural, see ``compare_versions``."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        _check_identifiers(self.prerelease, _PRERELEASE_ID_RE, "prerelease")
        _check_identifiers(self.build, _BUILD_ID_RE, "build")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title; ``type`` is lower-cased."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        return Bump.MAJOR if self.breaking else _TYPE_BUMPS[self.type]


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``; ``commits`` keeps the input order."""

    current: Version
    next: Version
    bump: Bump
    commits: tuple[CommitTitle, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _check_identifiers(identifiers: object, pattern: re.Pattern[str], label: str) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{label} must be a tuple of strings")
    for identifier in identifiers:
        if not isinstance(identifier, str):
            raise TypeError(f"{label} identifiers must be strings")
        if pattern.fullmatch(identifier) is None:
            raise ValueError(f"invalid {label} identifier {identifier!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError("version must be a string")
    match = _CORE_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(prerelease.split(".")) if prerelease is not None else (),
        tuple(build.split(".")) if build is not None else (),
    )


def _precedence_key(version: Version) -> tuple:
    identifiers = tuple(
        (0, int(part), "") if _NUMERIC_RE.fullmatch(part) else (1, 0, part)
        for part in version.prerelease
    )
    return (version.major, version.minor, version.patch, not version.prerelease, identifiers)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    key_a, key_b = _precedence_key(a), _precedence_key(b)
    return (key_a > key_b) - (key_a < key_b)


def parse_commit_title(title: str) -> CommitTitle:
    """Parse a single-line ``type(scope)!: description`` commit title."""
    if not isinstance(title, str):
        raise TypeError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError("malformed conventional commit title")
    commit_type = match["type"].lower()
    if commit_type not in _TYPE_BUMPS:
        raise ValueError(f"unknown commit type {commit_type!r}")
    return CommitTitle(
        type=commit_type,
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def bump_for(commits: Iterable[CommitTitle]) -> Bump:
    """Return the largest bump implied by ``commits`` (``NONE`` when empty)."""
    return max((commit.bump for commit in commits), default=Bump.NONE)


def _apply(version: Version, bump: Bump) -> Version:
    if bump is Bump.MAJOR:
        return Version(version.major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def _implied_level(base: Version) -> Bump:
    if base.minor == 0 and base.patch == 0:
        return Bump.MAJOR
    if base.patch == 0:
        return Bump.MINOR
    return Bump.PATCH


def _release_target(current: Version, bump: Bump) -> Version:
    if not current.prerelease:
        return _apply(current, bump)
    base = Version(current.major, current.minor, current.patch)
    return base if bump <= _implied_level(base) else _apply(base, bump)


def _prerelease_of(target: Version, current: Version, label: str) -> Version:
    counter = 1
    same_base = (current.major, current.minor, current.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    rest = current.prerelease[1:]
    if same_base and current.prerelease[:1] == (label,) and len(rest) == 1:
        if _NUMERIC_RE.fullmatch(rest[0]):
            counter = int(rest[0]) + 1
    return Version(target.major, target.minor, target.patch, (label, str(counter)))


def next_version(
    current: str | Version,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given conventional ``titles``."""
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError("current must be a version string or Version")
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of strings, not a single string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a string or None")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise ValueError(f"invalid prerelease label {prerelease!r}")

    commits: list[CommitTitle] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"titles[{index}]: {exc}") from None

    bump = bump_for(commits)
    if bump is Bump.NONE:
        return BumpResult(current, current, bump, tuple(commits))

    target = _release_target(current, bump)
    if prerelease is not None:
        target = _prerelease_of(target, current, prerelease)
    if compare_versions(target, current) <= 0:
        raise ValueError(f"next version {target} would not be greater than {current}")
    return BumpResult(current, target, bump, tuple(commits))
