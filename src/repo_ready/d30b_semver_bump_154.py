"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-154). The public entry points are:

- ``parse_version(text)`` -> ``Version``: strict SemVer 2.0.0 parsing.
  Build metadata is validated and then dropped (it does not affect bumps).
- ``parse_commit_title(title)`` -> ``CommitTitle``: strict conventional commit
  title parsing, ``type(scope)!: description``. ``!`` marks a breaking change.
- ``next_version(current, titles, *, prerelease=None)`` -> ``BumpResult``.

Bump levels, from the highest level present among the titles:

- ``major``: any breaking title (``!`` after the type/scope).
- ``minor``: ``feat`` titles.
- ``patch``: ``fix`` and ``perf`` titles.
- ``none``: anything else (including unknown types). With level ``none`` the
  current version is returned unchanged.

Prerelease rules:

- From a stable version, a bump increments the matching component and resets
  the lower ones (``1.2.3`` + minor -> ``1.3.0``).
- From a prerelease such as ``1.2.3-rc.1`` the pending release ``1.2.3`` already
  covers a ``patch`` bump, so the result is ``1.2.3``. A ``minor`` bump gives
  ``1.2.3`` only when the patch component is 0 (``1.2.0-rc.1`` -> ``1.2.0``),
  otherwise ``1.3.0``. A ``major`` bump gives ``1.0.0`` only from ``0.0.0``-based
  pending releases (``1.0.0-rc.1`` -> ``1.0.0``), otherwise the next major.
- With ``prerelease="rc"`` the result is a prerelease of the target release,
  ``<target>-rc.1``. If the current version is already ``<target>-rc.N``, the
  counter is incremented (``-rc.2``).

Errors: ``SemverBumpError`` (a ``ValueError``) for malformed values;
``TypeError`` when an argument or record has the wrong type. Results are
deterministic: the level does not depend on title order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

MAX_VERSION_LENGTH = 256
MAX_TITLE_LENGTH = 1000

LEVELS = ("none", "patch", "minor", "major")
_LEVEL_RANK = {name: rank for rank, name in enumerate(LEVELS)}

_TYPE_LEVEL = {"feat": "minor", "fix": "patch", "perf": "patch"}

_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?",
    re.ASCII,
)
_TITLE_RE = re.compile(
    r"([a-z]+)"
    r"(?:\(([A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(!)?"
    r": "
    r"([^\s](?:[^\r\n]*[^\s])?)",
    re.ASCII,
)
_PRE_LABEL_RE = re.compile(r"[0-9A-Za-z-]+", re.ASCII)


class SemverBumpError(ValueError):
    """Raised when a version, commit title, or prerelease label is malformed."""


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version without build metadata."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if type(value) is not int:
                raise TypeError(f"{field} must be an int, not {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{field} must be non-negative, got {value}")
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple of strings")
        for ident in self.prerelease:
            if type(ident) is not str:
                raise TypeError("prerelease identifiers must be str")
            if not re.fullmatch(_PRE_ID, ident, re.ASCII):
                raise SemverBumpError(f"invalid prerelease identifier: {ident!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> str:
        """Bump level this title requests on its own."""
        if self.breaking:
            return "major"
        return _TYPE_LEVEL.get(self.type, "none")


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``: the level applied and the resulting version."""

    level: str
    current: Version
    version: Version


def _require_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 version string such as ``1.2.3-rc.1+build.5``."""
    value = _require_str(text, "version")
    if not value or len(value) > MAX_VERSION_LENGTH:
        raise SemverBumpError(f"version must be 1..{MAX_VERSION_LENGTH} characters")
    match = _VERSION_RE.fullmatch(value)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {value!r}")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre_text = match.group(4)
    prerelease = tuple(pre_text.split(".")) if pre_text else ()
    return Version(major, minor, patch, prerelease)


def parse_commit_title(title: object) -> CommitTitle:
    """Parse ``type(scope)!: description`` into a ``CommitTitle``."""
    value = _require_str(title, "title")
    if not value or len(value) > MAX_TITLE_LENGTH:
        raise SemverBumpError(f"title must be 1..{MAX_TITLE_LENGTH} characters")
    match = _TITLE_RE.fullmatch(value)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {value!r}")
    commit_type, scope, bang, description = match.groups()
    return CommitTitle(commit_type, scope, bang is not None, description)


def _parse_titles(titles: object) -> list[CommitTitle]:
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not a single string")
    parsed: list[CommitTitle] = []
    for item in titles:
        if type(item) is not str:
            raise TypeError(f"each title must be a str, not {type(item).__name__}")
        parsed.append(parse_commit_title(item))
    return parsed


def bump_level(titles: Iterable[str]) -> str:
    """Return the highest bump level requested by ``titles`` (``none`` if empty)."""
    level = "none"
    for title in _parse_titles(titles):
        if _LEVEL_RANK[title.level] > _LEVEL_RANK[level]:
            level = title.level
    return level


def _coerce_version(current: object) -> Version:
    if isinstance(current, Version):
        return current
    return parse_version(current)


def _stable_bump(base: Version, level: str) -> tuple[int, int, int]:
    if level == "major":
        return base.major + 1, 0, 0
    if level == "minor":
        return base.major, base.minor + 1, 0
    return base.major, base.minor, base.patch + 1


def _prerelease_target(base: Version, level: str) -> tuple[int, int, int]:
    """Stable target for a bump when ``base`` is itself a prerelease."""
    if level == "major":
        if base.minor == 0 and base.patch == 0:
            return base.major, 0, 0
        return base.major + 1, 0, 0
    if level == "minor":
        if base.patch == 0:
            return base.major, base.minor, 0
        return base.major, base.minor + 1, 0
    return base.major, base.minor, base.patch


def next_version(
    current: object,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the version that ``titles`` release on top of ``current``.

    ``current`` is a ``Version`` or a SemVer string. ``prerelease`` is an
    optional identifier (for example ``"rc"``) that makes the result a
    prerelease of the target release. Raises ``SemverBumpError`` for malformed
    values and ``TypeError`` for arguments or records of the wrong type.
    """
    base = _coerce_version(current)
    label = None
    if prerelease is not None:
        label = _require_str(prerelease, "prerelease")
        if not _PRE_LABEL_RE.fullmatch(label) or label.isdigit():
            raise SemverBumpError(f"invalid prerelease label: {label!r}")

    level = bump_level(titles)
    if level == "none":
        return BumpResult("none", base, base)

    if base.prerelease:
        target = _prerelease_target(base, level)
    else:
        target = _stable_bump(base, level)

    if label is None:
        version = Version(*target)
    else:
        number = 1
        base_line = (base.major, base.minor, base.patch) == target
        if (
            base.prerelease
            and base_line
            and len(base.prerelease) == 2
            and base.prerelease[0] == label
            and base.prerelease[1].isdigit()
        ):
            number = int(base.prerelease[1]) + 1
        version = Version(*target, prerelease=(label, str(number)))
    return BumpResult(level, base, version)
