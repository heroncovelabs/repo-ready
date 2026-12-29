"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Variant d29a-064. Pure standard library, no external dependencies.

Public API
----------
- :func:`parse_version` / :class:`SemVer`: strict SemVer 2.0.0 values. Build
  metadata (``+...``) is accepted and dropped because it does not take part in
  precedence or version selection.
- :func:`parse_commit_title`: parse one ``type(scope)!: description`` title into
  a :class:`ParsedCommit`.
- :func:`next_version`: derive the next version from the current version and
  an iterable of titles; returns a :class:`BumpResult`.

Bump rules
----------
- ``!`` after the type/scope (a breaking change) -> major, for any type.
- ``feat`` -> minor.
- ``fix`` and ``perf`` -> patch.
- ``build``, ``chore``, ``ci``, ``docs``, ``refactor``, ``revert``, ``style``
  and ``test`` -> no release (listed in ``BumpResult.ignored``).
- Any other type is malformed and rejected.

Prerelease handling follows npm's ``semver.inc`` conventions: a prerelease
whose core already is the pending release is graduated to that release
without a further bump (``1.2.0-rc.1`` + fix -> ``1.2.0``), and an explicit
``prerelease`` identifier increments the counter of an existing prerelease of
the same identifier (``1.2.0-rc.1`` -> ``1.2.0-rc.2``).

Errors
------
Wrong argument types raise :class:`TypeError`. Wrong values (malformed
versions or titles, out-of-range numbers, overflow) raise
:class:`SemverBumpError`, a :class:`ValueError` subclass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import total_ordering

__all__ = [
    "BREAKING",
    "MAJOR",
    "MINOR",
    "MAX_COMPONENT",
    "NONE",
    "PATCH",
    "BumpResult",
    "ParsedCommit",
    "SemVer",
    "SemverBumpError",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

# Largest allowed major/minor/patch value and numeric prerelease identifier.
MAX_COMPONENT = 2**63 - 1

NONE = "none"
PATCH = "patch"
MINOR = "minor"
MAJOR = "major"
BREAKING = MAJOR

_LEVEL_RANK = {NONE: 0, PATCH: 1, MINOR: 2, MAJOR: 3}

_RELEASE_TYPES = {"feat": MINOR, "fix": PATCH, "perf": PATCH}
_NO_RELEASE_TYPES = frozenset(
    {"build", "chore", "ci", "docs", "refactor", "revert", "style", "test"}
)

_NUMERIC_RE = r"(?:0|[1-9][0-9]{0,18})"
_IDENT_RE = re.compile(r"[0-9A-Za-z-]+")
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC_RE})\.(?P<minor>{_NUMERIC_RE})\.(?P<patch>{_NUMERIC_RE})"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>.*)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions or titles and for out-of-range values."""


def _is_numeric_ident(ident: str) -> bool:
    return ident.isdigit()


def _check_prerelease_ident(ident: str) -> None:
    if not _IDENT_RE.fullmatch(ident):
        raise SemverBumpError(f"invalid prerelease identifier: {ident!r}")
    if _is_numeric_ident(ident):
        if len(ident) > 19 or (len(ident) > 1 and ident[0] == "0"):
            raise SemverBumpError(f"invalid numeric prerelease identifier: {ident!r}")
        if int(ident) > MAX_COMPONENT:
            raise SemverBumpError(f"prerelease identifier exceeds {MAX_COMPONENT}: {ident!r}")


@total_ordering
@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version (build metadata is not stored)."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be int, not {type(value).__name__}")
            if not 0 <= value <= MAX_COMPONENT:
                raise SemverBumpError(f"{name} out of range 0..{MAX_COMPONENT}: {value}")
        if type(self.prerelease) is not tuple:
            raise TypeError(f"prerelease must be tuple, not {type(self.prerelease).__name__}")
        for ident in self.prerelease:
            if type(ident) is not str:
                raise TypeError(f"prerelease identifiers must be str, not {type(ident).__name__}")
            _check_prerelease_ident(ident)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text

    def core(self) -> SemVer:
        """Return this version without its prerelease."""
        return SemVer(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build metadata ignored)."""
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return core + (1, ())
        idents = tuple(
            (0, int(ident), "") if _is_numeric_ident(ident) else (1, 0, ident)
            for ident in self.prerelease
        )
        return core + (0, idents)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.precedence_key() < other.precedence_key()


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if type(text) is not str:
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    prerelease = tuple(pre.split(".")) if pre is not None else ()
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        prerelease,
    )


@dataclass(frozen=True)
class ParsedCommit:
    """One validated Conventional Commit title."""

    title: str
    type: str
    scope: str | None
    description: str
    breaking: bool
    level: str


def parse_commit_title(title: object) -> ParsedCommit:
    """Parse ``type(scope)!: description`` into a :class:`ParsedCommit`."""
    if type(title) is not str:
        raise TypeError(f"commit title must be str, not {type(title).__name__}")
    if not title or title != title.strip():
        raise SemverBumpError(f"commit title must be non-empty without outer whitespace: {title!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in title):
        raise SemverBumpError(f"commit title contains control characters: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a Conventional Commit title: {title!r}")
    commit_type = match.group("type")
    scope = match.group("scope")
    if scope is not None and (not scope or scope != scope.strip()):
        raise SemverBumpError(f"invalid commit scope in {title!r}")
    description = match.group("description")
    if not description or description != description.strip():
        raise SemverBumpError(f"invalid commit description in {title!r}")
    breaking = match.group("bang") is not None
    if breaking:
        level = MAJOR
    elif commit_type in _RELEASE_TYPES:
        level = _RELEASE_TYPES[commit_type]
    elif commit_type in _NO_RELEASE_TYPES:
        level = NONE
    else:
        raise SemverBumpError(f"unknown commit type {commit_type!r} in {title!r}")
    return ParsedCommit(
        title=title,
        type=commit_type,
        scope=scope,
        description=description,
        breaking=breaking,
        level=level,
    )


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`next_version`.

    ``releasable`` and ``ignored`` keep the input order of the titles.
    """

    current: SemVer
    next: SemVer
    level: str
    releasable: tuple[ParsedCommit, ...]
    ignored: tuple[ParsedCommit, ...]


def _bump_stable(version: SemVer, level: str) -> SemVer:
    if level == MAJOR:
        return SemVer(version.major + 1, 0, 0)
    if level == MINOR:
        return SemVer(version.major, version.minor + 1, 0)
    if level == PATCH:
        return SemVer(version.major, version.minor, version.patch + 1)
    return version.core()


def _graduate(version: SemVer, level: str) -> SemVer:
    """Release target for a prerelease: the pending core already covers some bumps."""
    if level == MAJOR:
        if version.minor == 0 and version.patch == 0:
            return version.core()
        return _bump_stable(version, MAJOR)
    if level == MINOR:
        if version.patch == 0:
            return version.core()
        return _bump_stable(version, MINOR)
    return version.core()


def _release_target(current: SemVer, level: str) -> SemVer:
    if current.prerelease:
        return _graduate(current, level)
    return _bump_stable(current, level)


def _increment_prerelease(current: SemVer) -> SemVer:
    idents = list(current.prerelease)
    if _is_numeric_ident(idents[-1]):
        bumped = int(idents[-1]) + 1
        if bumped > MAX_COMPONENT:
            raise SemverBumpError("prerelease counter overflow")
        idents[-1] = str(bumped)
    else:
        idents.append("1")
    return SemVer(current.major, current.minor, current.patch, tuple(idents))


def _coerce_current(current: object) -> SemVer:
    if isinstance(current, SemVer):
        return current
    if type(current) is str:
        return parse_version(current)
    raise TypeError(f"current must be str or SemVer, not {type(current).__name__}")


def _coerce_titles(titles: object) -> list[ParsedCommit]:
    if isinstance(titles, (str, bytes, bytearray)):
        raise TypeError("titles must be an iterable of str, not a single string")
    if not isinstance(titles, Iterable):
        raise TypeError(f"titles must be an iterable, not {type(titles).__name__}")
    return [parse_commit_title(title) for title in titles]


def _coerce_prerelease(prerelease: object) -> str | None:
    if prerelease is None:
        return None
    if type(prerelease) is not str:
        raise TypeError(f"prerelease must be str or None, not {type(prerelease).__name__}")
    if not prerelease:
        raise SemverBumpError("prerelease identifier must not be empty")
    _check_prerelease_ident(prerelease)
    if _is_numeric_ident(prerelease):
        raise SemverBumpError(f"prerelease identifier must not be numeric: {prerelease!r}")
    return prerelease


def next_version(
    current: str | SemVer,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version implied by ``titles`` applied to ``current``.

    ``titles`` are Conventional Commit titles in input order. With no
    releasable titles the version is unchanged and ``level`` is ``"none"``
    (unless ``prerelease`` asks for a counter increment). With ``prerelease``
    set, the result carries that identifier: an existing prerelease of the same
    identifier whose core is already the release target gets its counter
    incremented; otherwise the release target is returned as ``<id>.1``.
    """
    version = _coerce_current(current)
    pre_id = _coerce_prerelease(prerelease)
    commits = _coerce_titles(titles)

    level = NONE
    for commit in commits:
        if _LEVEL_RANK[commit.level] > _LEVEL_RANK[level]:
            level = commit.level
    releasable = tuple(c for c in commits if c.level != NONE)
    ignored = tuple(c for c in commits if c.level == NONE)

    if pre_id is None:
        if level == NONE:
            nxt = version
        else:
            nxt = _release_target(version, level)
    else:
        target = _release_target(version, level)
        same_line = (
            bool(version.prerelease)
            and version.prerelease[0] == pre_id
            and target == version.core()
        )
        if same_line:
            nxt = _increment_prerelease(version)
        elif level == NONE:
            nxt = version
        else:
            nxt = SemVer(target.major, target.minor, target.patch, (pre_id, "1"))

    return BumpResult(
        current=version,
        next=nxt,
        level=level,
        releasable=releasable,
        ignored=ignored,
    )
