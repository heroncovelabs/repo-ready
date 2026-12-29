"""Compute the next SemVer 2.0.0 version from conventional commit titles.

``next_version`` takes the current version and an iterable of commit titles
(``type(scope)!: description``) and returns the version the release carries:

- a ``!`` after the type or scope marks a breaking change and forces a major
  bump;
- ``feat`` forces at least a minor bump, ``fix`` and ``perf`` a patch bump;
  other well-formed types release nothing;
- the highest level over all titles wins, so the result never depends on the
  order of the titles;
- with no releasable title the current version is returned unchanged;
- a prerelease current version is finalised when the bump already reaches its
  base version (``1.0.0-rc.1`` + ``fix`` -> ``1.0.0``); otherwise the bump is
  applied (``1.0.1-rc.1`` + ``feat`` -> ``1.1.0``);
- build metadata on the current version is dropped from the result.

Malformed versions, titles, or prerelease identifiers raise
``SemverBumpError`` (or its subclass ``CommitParseError``); non-string
arguments raise ``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "Commit",
    "CommitParseError",
    "SemVer",
    "SemverBumpError",
    "highest_bump",
    "next_version",
    "parse_commit",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised when a version, commit title, or prerelease identifier is malformed."""


class CommitParseError(SemverBumpError):
    """Raised when a commit title is not a conventional commit title."""


class BumpLevel(IntEnum):
    """Release level implied by commits; larger values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUMERIC_ID = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC_ID})\.(?P<minor>{_NUMERIC_ID})\.(?P<patch>{_NUMERIC_ID})"
    rf"(?:-(?P<pre>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_NUMERIC_IDENTIFIER_RE = re.compile(_NUMERIC_ID)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<breaking>!)?"
    r": (?P<description>\S[^\r\n]*)"
)
_TYPE_LEVELS = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 core version with optional prerelease identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def base(self) -> SemVer:
        """Return this version without its prerelease identifiers."""
        return SemVer(self.major, self.minor, self.patch)

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return f"{core}-{'.'.join(self.prerelease)}"
        return core


@dataclass(frozen=True)
class Commit:
    """A parsed conventional commit title."""

    commit_type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        """Release level this commit implies."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.commit_type, BumpLevel.NONE)


def parse_version(text: str) -> SemVer:
    """Parse a SemVer 2.0.0 string, dropping any build metadata."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    prerelease = tuple(match["pre"].split(".")) if match["pre"] else ()
    return SemVer(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        prerelease,
    )


def parse_commit(title: str) -> Commit:
    """Parse a conventional commit title such as ``feat(api)!: drop v1``."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitParseError(f"not a conventional commit title: {title!r}")
    return Commit(
        commit_type=match["type"].lower(),
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def highest_bump(titles: Iterable[str]) -> BumpLevel:
    """Return the highest release level implied by ``titles``.

    An empty iterable yields ``BumpLevel.NONE``.  Every title is validated,
    so one malformed title raises ``CommitParseError``.
    """
    if isinstance(titles, str):
        raise TypeError("titles must be an iterable of str, not str")
    return max((parse_commit(title).level for title in titles), default=BumpLevel.NONE)


def _release_core(current: SemVer, level: BumpLevel) -> SemVer:
    """Return the stable version that ``level`` produces from ``current``."""
    if level is BumpLevel.MAJOR:
        if current.prerelease and current.minor == 0 and current.patch == 0:
            return current.base()
        return SemVer(current.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if current.prerelease and current.patch == 0:
            return current.base()
        return SemVer(current.major, current.minor + 1, 0)
    if current.prerelease:
        return current.base()
    return SemVer(current.major, current.minor, current.patch + 1)


def next_version(
    current: str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> str:
    """Return the next SemVer string for ``current`` given commit ``titles``.

    With ``prerelease`` set (for example ``"rc"``) the result is a prerelease of
    the next stable version: ``rc.1`` for a new prerelease line, or the counter
    of the current prerelease when it already is ``<identifier>.<n>`` for the
    same target version.  An identifier must contain at least one letter or
    hyphen and may not contain dots.  When no title is releasable the current
    version is returned unchanged.
    """
    version = parse_version(current)
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(
                f"prerelease must be str or None, not {type(prerelease).__name__}"
            )
        if _PRERELEASE_IDENTIFIER_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease identifier: {prerelease!r}")
    level = highest_bump(titles)
    if level is BumpLevel.NONE:
        return str(version)

    target = _release_core(version, level)
    if prerelease is None:
        return str(target)

    if (
        version.prerelease
        and version.base() == target
        and len(version.prerelease) == 2
        and version.prerelease[0] == prerelease
        and _NUMERIC_IDENTIFIER_RE.fullmatch(version.prerelease[1])
    ):
        counter = int(version.prerelease[1]) + 1
    else:
        counter = 1
    return str(SemVer(target.major, target.minor, target.patch, (prerelease, str(counter))))
