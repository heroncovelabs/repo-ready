"""Compute the next SemVer 2.0.0 version from conventional commit titles.

``next_version`` takes the current version (``MAJOR.MINOR.PATCH`` with optional
pre-release and build metadata) and an ordered sequence of commit titles in
the Conventional Commits form ``type(scope)!: description``:

- a ``!`` before the colon, or a ``feat``/``fix``/``perf`` type, selects the
  bump level; ``!`` always means *major* (breaking change);
- ``feat`` means *minor*; ``fix`` and ``perf`` mean *patch*;
- any other valid type (``docs``, ``chore``, ...) does not bump anything.

The highest level wins and does not depend on the order of the titles.  A
pre-release current version is promoted to its core when the bump level is
already satisfied by that core (``1.0.0-rc.1`` + breaking change -> ``1.0.0``;
``1.2.0-rc.1`` + ``feat`` -> ``1.2.0``; any fix to a pre-release -> its core).
With ``prerelease="rc"`` the result is ``<core>-rc.N``, where ``N`` continues an
existing ``rc`` pre-release of the same core and otherwise starts at ``1``.

Malformed input raises :class:`SemverBumpError` (a ``ValueError``) or
``TypeError`` for wrong types.  With ``strict=False`` non-conventional titles
are skipped and reported in :attr:`BumpResult.skipped` instead.

Build metadata of the current version is dropped from the result, as SemVer
ignores it for precedence.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "BumpResult",
    "SemverBumpError",
    "parse_commit_title",
    "parse_version",
    "next_version",
]

_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>[^\r\n]*\S[^\r\n]*)"
)
_PRE_RC_RE = re.compile(r"(?P<label>[A-Za-z][0-9A-Za-z-]*)\.(?P<num>0|[1-9][0-9]*)")
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")

_LEVEL_BY_TYPE = {"feat": "minor", "fix": "patch", "perf": "patch"}


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or arguments."""


class BumpLevel(IntEnum):
    """Bump level; higher values dominate lower ones."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    raw: str

    @property
    def level(self) -> BumpLevel:
        """Bump level implied by this commit alone."""
        if self.breaking:
            return BumpLevel.MAJOR
        name = _LEVEL_BY_TYPE.get(self.type.lower())
        if name == "minor":
            return BumpLevel.MINOR
        if name == "patch":
            return BumpLevel.PATCH
        return BumpLevel.NONE


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`next_version`.

    ``next_version`` is ``None`` when no commit requires a release.
    ``commits`` holds the parsed titles in input order; ``skipped`` holds the
    titles ignored in non-strict mode.
    """

    current: str
    next_version: str | None
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class _Version:
    major: int
    minor: int
    patch: int
    pre: str | None

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)


def parse_version(version: str) -> _Version:
    """Parse ``version`` strictly; raise :class:`SemverBumpError` otherwise."""
    if not isinstance(version, str):
        raise TypeError(f"version must be str, not {type(version).__name__}")
    match = _VERSION_RE.fullmatch(version)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version: {version!r}")
    return _Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        match["pre"],
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse one conventional commit title strictly.

    Raises ``TypeError`` for non-``str`` input and :class:`SemverBumpError`
    for titles that are not in ``type(scope)!: description`` form.
    """
    if not isinstance(title, str):
        raise TypeError(f"commit title must be str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match["type"],
        scope=match["scope"],
        description=match["description"],
        breaking=match["breaking"] is not None,
        raw=title,
    )


def _check_titles(titles: object) -> list[str]:
    if not isinstance(titles, (list, tuple)):
        raise TypeError(
            f"commit titles must be a list or tuple, not {type(titles).__name__}"
        )
    for index, title in enumerate(titles):
        if not isinstance(title, str):
            raise TypeError(
                f"commit title at index {index} must be str, not {type(title).__name__}"
            )
    return list(titles)


def _promotes(core: tuple[int, int, int], level: BumpLevel) -> bool:
    """True when ``core`` (of a pre-release) already satisfies ``level``."""
    _, minor, patch = core
    if level is BumpLevel.PATCH:
        return True
    if level is BumpLevel.MINOR:
        return patch == 0
    if level is BumpLevel.MAJOR:
        return minor == 0 and patch == 0
    return False


def _bump_core(core: tuple[int, int, int], level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if level is BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def next_version(
    current: str,
    titles: Sequence[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Return the next version implied by ``titles`` applied to ``current``.

    ``titles`` must be a list or tuple of commit titles.  ``prerelease`` is an
    optional identifier such as ``"rc"``; it must start with a letter and hold
    only letters, digits and hyphens.  ``strict`` controls whether a
    non-conventional title raises (default) or is skipped and reported.
    """
    base = parse_version(current)
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(
                f"prerelease must be str or None, not {type(prerelease).__name__}"
            )
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid prerelease identifier: {prerelease!r}")
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")

    commits: list[ConventionalCommit] = []
    skipped: list[str] = []
    for title in _check_titles(titles):
        try:
            commits.append(parse_commit_title(title))
        except SemverBumpError:
            if strict:
                raise
            skipped.append(title)

    level = max((c.level for c in commits), default=BumpLevel.NONE)
    if level is BumpLevel.NONE:
        return BumpResult(current, None, level, tuple(commits), tuple(skipped))

    if base.pre is not None and _promotes(base.core, level):
        target = base.core
    else:
        target = _bump_core(base.core, level)

    if prerelease is None:
        result = ".".join(str(part) for part in target)
    else:
        number = 1
        if base.pre is not None:
            rc = _parse_rc(base.pre)
            if rc is not None and rc[0] == prerelease and base.core == target:
                number = rc[1] + 1
        result = f"{'.'.join(str(part) for part in target)}-{prerelease}.{number}"

    return BumpResult(current, result, level, tuple(commits), tuple(skipped))


def _parse_rc(pre: str) -> tuple[str, int] | None:
    match = _PRE_RC_RE.fullmatch(pre)
    if match is None:
        return None
    return match["label"], int(match["num"])
