"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Pure standard library (variant d30a-204).

``compute_next_version`` takes the current version and an iterable of commit
titles such as ``feat(api)!: drop v1 endpoints`` and returns a ``BumpResult``:

- A ``!`` before the colon marks a breaking change and bumps MAJOR.
- ``feat`` bumps MINOR; ``fix`` and ``perf`` bump PATCH; any other
  well-formed type (``docs``, ``chore``, ...) causes no bump.
- The highest bump wins, so the result does not depend on commit order.
- With no bumping commits the current version is returned unchanged.
- A prerelease current version already reserves its core version: it is only
  moved past when the bump requires it (``1.2.0-rc.1`` + ``feat`` ->
  ``1.2.0``, + ``feat!`` -> ``2.0.0``).
- Passing ``prerelease="rc"`` yields ``<core>-rc.N``. ``N`` continues the
  current counter when the core and label are unchanged, else starts at 1.
  A result that would not have higher precedence than the current version
  (for example ``1.2.0-beta.1`` -> ``1.2.0-alpha.1``) is rejected.
- Build metadata is accepted on input and dropped from bumped versions.

All input is validated strictly; anything malformed raises ``SemverBumpError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "Bump",
    "BumpResult",
    "Commit",
    "SemverBumpError",
    "Version",
    "compare_versions",
    "compute_next_version",
    "parse_commit_title",
]

_NUMBER = r"0|[1-9][0-9]*"
_IDENTIFIERS = r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_IDENTIFIERS}))?"
    rf"(?:\+(?P<build>{_IDENTIFIERS}))?"
)
_NUMERIC_ID_RE = re.compile(_NUMBER)
_PRERELEASE_ID_RE = re.compile(rf"{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*")
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[A-Za-z0-9_./-]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\s](?:[^\r\n]*[^\s])?)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or options."""


class Bump(IntEnum):
    """Release bump levels, ordered so that ``max`` picks the strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS = {"feat": Bump.MINOR, "fix": Bump.PATCH, "perf": Bump.PATCH}


def _check_identifiers(value: object, pattern: re.Pattern[str], field: str) -> None:
    if not isinstance(value, tuple):
        raise SemverBumpError(f"{field} must be a tuple of strings, got {value!r}")
    for identifier in value:
        if not isinstance(identifier, str) or pattern.fullmatch(identifier) is None:
            raise SemverBumpError(f"invalid {field} identifier: {identifier!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; build metadata does not affect precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{field} must be a non-negative integer, got {value!r}")
        _check_identifiers(self.prerelease, _PRERELEASE_ID_RE, "prerelease")
        _check_identifiers(self.build, _BUILD_ID_RE, "build")

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict SemVer string (no ``v`` prefix or surrounding space)."""
        if not isinstance(text, str):
            raise SemverBumpError(f"version must be a string, got {text!r}")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"invalid semantic version: {text!r}")
        prerelease, build = match["prerelease"], match["build"]
        return cls(
            int(match["major"]),
            int(match["minor"]),
            int(match["patch"]),
            tuple(prerelease.split(".")) if prerelease else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.core)
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Commit:
    """A parsed Conventional Commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        return _TYPE_BUMPS.get(self.type, Bump.NONE)


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``compute_next_version``; ``commits`` keeps input order."""

    current: Version
    next: Version
    bump: Bump
    commits: tuple[Commit, ...]


def parse_commit_title(title: str) -> Commit:
    """Parse ``type(scope)!: description``; the type is case-insensitive."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {title!r}")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return Commit(
        type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def _coerce(version: Version | str) -> Version:
    return version if isinstance(version, Version) else Version.parse(version)


def _precedence_key(version: Version) -> tuple:
    if not version.prerelease:
        return (*version.core, 1, ())
    identifiers = tuple(
        (0, int(part), "") if _NUMERIC_ID_RE.fullmatch(part) else (1, 0, part)
        for part in version.prerelease
    )
    return (*version.core, 0, identifiers)


def compare_versions(left: Version | str, right: Version | str) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    left_key, right_key = _precedence_key(_coerce(left)), _precedence_key(_coerce(right))
    return (left_key > right_key) - (left_key < right_key)


def _next_core(version: Version, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = version.core
    if version.prerelease:
        if bump is Bump.MAJOR and (minor or patch):
            return major + 1, 0, 0
        if bump is Bump.MINOR and patch:
            return major, minor + 1, 0
        return major, minor, patch
    if bump is Bump.MAJOR:
        return major + 1, 0, 0
    if bump is Bump.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def compute_next_version(
    current: Version | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version implied by ``titles`` (see module docstring)."""
    version = _coerce(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise SemverBumpError("titles must be an iterable of commit title strings")
    if prerelease is not None and (not isinstance(prerelease, str) or _LABEL_RE.fullmatch(prerelease) is None):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")

    commits = []
    for index, title in enumerate(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError as exc:
            raise SemverBumpError(f"commit {index}: {exc}") from None

    bump = max((commit.bump for commit in commits), default=Bump.NONE)
    if bump is Bump.NONE:
        return BumpResult(version, version, bump, tuple(commits))

    core = _next_core(version, bump)
    if prerelease is None:
        result = Version(*core)
    else:
        counter = 1
        current_pre = version.prerelease
        if (
            version.core == core
            and len(current_pre) == 2
            and current_pre[0] == prerelease
            and _NUMERIC_ID_RE.fullmatch(current_pre[1])
        ):
            counter = int(current_pre[1]) + 1
        result = Version(*core, (prerelease, str(counter)))

    if compare_versions(result, version) <= 0:
        raise SemverBumpError(f"next version {result} would not advance past {version}")
    return BumpResult(version, result, bump, tuple(commits))
