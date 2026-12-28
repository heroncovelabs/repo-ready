"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Commit titles follow the Conventional Commits header
form ``type(scope)!: description``:

- a ``!`` after the type/scope marks a breaking change -> major bump;
- ``feat`` -> minor bump;
- ``fix`` and ``perf`` -> patch bump;
- every other well-formed type (``docs``, ``chore``, ...) -> no bump.

The overall bump is the highest bump of all commits, so the result does not
depend on commit order. Titles that are not well-formed headers are rejected.

Prerelease handling: when the current version is a prerelease, its
``MAJOR.MINOR.PATCH`` core is the release being prepared. That core is kept if
it already covers the required bump (for example ``1.1.0-rc.1`` covers a minor
bump) and is bumped otherwise. Requesting a prerelease ``label`` yields
``label.1`` on a new core, or increments the counter when the label is
unchanged (``1.1.0-rc.1`` -> ``1.1.0-rc.2``). Without a label a prerelease is
promoted to its release. When no commit warrants a bump the current version is
returned unchanged. Build metadata is never carried over.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "Commit",
    "ReleasePlan",
    "SemverBumpError",
    "Version",
    "compare_versions",
    "parse_commit_title",
    "parse_version",
    "plan_release",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S.*)"
)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class Bump(enum.IntEnum):
    """Release bump levels, ordered so that ``max`` picks the strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; identifiers are stored without separators."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")
        for name, separator in (("prerelease", "-"), ("build", "+")):
            identifiers = getattr(self, name)
            if not isinstance(identifiers, tuple) or not all(isinstance(part, str) for part in identifiers):
                raise SemverBumpError(f"{name} must be a tuple of strings, got {identifiers!r}")
            if not identifiers:
                continue
            dotted = any("." in part for part in identifiers)
            if dotted or _VERSION_RE.fullmatch("0.0.0" + separator + ".".join(identifiers)) is None:
                raise SemverBumpError(f"invalid {name} identifiers: {identifiers!r}")

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def core(self) -> Version:
        """The ``MAJOR.MINOR.PATCH`` release without prerelease or build."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        identifiers = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, identifiers)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        if self.type in _MINOR_TYPES:
            return Bump.MINOR
        if self.type in _PATCH_TYPES:
            return Bump.PATCH
        return Bump.NONE


@dataclass(frozen=True)
class ReleasePlan:
    """The outcome of :func:`plan_release`; ``commits`` keep input order."""

    current: Version
    next: Version
    bump: Bump
    commits: tuple[Commit, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def compare_versions(left: Version | str, right: Version | str) -> int:
    """Return -1, 0 or 1 comparing ``left`` and ``right`` by SemVer precedence."""
    left_key = _coerce_version(left).precedence_key()
    right_key = _coerce_version(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def parse_commit_title(title: object) -> Commit:
    """Parse a single-line conventional commit header such as ``feat(api)!: x``."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {type(title).__name__}")
    match = _COMMIT_RE.fullmatch(title.strip())
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("breaking") is not None,
        description=match.group("description").strip(),
    )


def plan_release(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> ReleasePlan:
    """Compute the next version after ``current`` for the given commit titles.

    ``prerelease`` names a prerelease label (``"rc"``, ``"beta"``) to produce a
    prerelease instead of a release. Raises :class:`SemverBumpError` for any
    invalid input, or when the requested label would not sort above
    ``current`` (for example moving from ``rc`` back to ``beta``).
    """
    version = _coerce_version(current)
    if isinstance(titles, str):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    commits: list[Commit] = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit #{index}: {exc}") from None
    if prerelease is not None and (not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    bump = max((commit.bump for commit in commits), default=Bump.NONE)
    if bump is Bump.NONE:
        nxt = version
    else:
        nxt = _next_version(version, bump, prerelease)
        if compare_versions(nxt, version) <= 0:
            raise SemverBumpError(f"next version {nxt} would not be greater than {version}")
    return ReleasePlan(current=version, next=nxt, bump=bump, commits=tuple(commits))


def _coerce_version(value: Version | str) -> Version:
    return value if isinstance(value, Version) else parse_version(value)


def _bump_core(version: Version, bump: Bump) -> Version:
    """Return the release core that ``bump`` leads to from ``version``."""
    if version.is_prerelease:
        covers_major = version.minor == 0 and version.patch == 0
        if bump is Bump.MAJOR and not covers_major:
            return Version(version.major + 1, 0, 0)
        if bump is Bump.MINOR and version.patch != 0:
            return Version(version.major, version.minor + 1, 0)
        return version.core
    if bump is Bump.MAJOR:
        return Version(version.major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def _next_version(version: Version, bump: Bump, label: str | None) -> Version:
    core = _bump_core(version, bump)
    if label is None:
        return core
    pre = version.prerelease
    same_series = core == version.core and len(pre) == 2 and pre[0] == label and pre[1].isdigit()
    counter = int(pre[1]) + 1 if same_series else 1
    return Version(core.major, core.minor, core.patch, (label, str(counter)))
