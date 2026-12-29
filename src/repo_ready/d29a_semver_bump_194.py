"""Next SemVer 2.0.0 version from Conventional Commit titles (variant d29a-194).

The module is stdlib-only and deterministic.  Its public surface is:

- :class:`SemVer` -- an immutable, validated semantic version with the
  precedence rules of SemVer 2.0.0 section 11.
- :class:`ConventionalCommit` -- a parsed commit title.
- :func:`parse_commit_title` / :func:`parse_commit_titles` -- title parsing.
- :func:`bump_level` -- the highest :class:`BumpLevel` a set of commits asks for.
- :func:`next_version` -- the version a release from a current version and a
  list of commit titles should carry.

Bump rules (only the title is inspected, not the body or footers):

- a ``!`` before the colon (``feat!: ...``, ``refactor(api)!: ...``) is a
  breaking change and requests a MAJOR bump, whatever the type;
- ``feat`` requests a MINOR bump;
- ``fix`` and ``perf`` request a PATCH bump;
- any other well-formed type (``docs``, ``chore``, ...) requests nothing.

Pre-release handling follows the usual ``inc`` semantics: when the current
version is a pre-release whose core already equals the bumped core (for
example ``1.2.0-rc.1`` with a ``fix``), the release simply drops the
pre-release tag; otherwise the core is bumped as usual.  With a
``prerelease`` tag such as ``"rc"`` the result is ``<core>-rc.1``, or
``<core>-rc.<n+1>`` when the current version already is ``<core>-rc.<n>``.

Malformed input raises :class:`CommitTitleError` (a :class:`ValueError`) or
:class:`TypeError` for wrong argument types.  Build metadata (``+build``) is
accepted when parsing a version and ignored for precedence and output.
"""

from __future__ import annotations

import enum
import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "MAX_COMPONENT",
    "BumpLevel",
    "CommitTitleError",
    "ConventionalCommit",
    "SemVer",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_commit_titles",
]

#: Largest allowed major/minor/patch component and numeric pre-release identifier.
MAX_COMPONENT = 2**63 - 1

_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")
_PRERELEASE_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_SEMVER_RE = re.compile(
    r"(?P<major>[0-9]+)\.(?P<minor>[0-9]+)\.(?P<patch>[0-9]+)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TYPE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_SCOPE_RE = re.compile(r"[^()\r\n]+")
_DESCRIPTION_RE = re.compile(r"\S(?:.*\S)?")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)


class CommitTitleError(ValueError):
    """Raised for a malformed commit title, version string or pre-release tag."""


class BumpLevel(enum.IntEnum):
    """Version component a release should increase; higher means larger."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_component(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    if value > MAX_COMPONENT:
        raise ValueError(f"{name} must be <= {MAX_COMPONENT}, got {value}")
    return value


def _check_prerelease_id(value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"pre-release identifier must be a str, not {type(value).__name__}")
    if not _PRERELEASE_ID_RE.fullmatch(value):
        raise CommitTitleError(f"invalid pre-release identifier: {value!r}")
    if value.isdigit():
        if not _NUMERIC_RE.fullmatch(value):
            raise CommitTitleError(f"numeric pre-release identifier has leading zero: {value!r}")
        if int(value) > MAX_COMPONENT:
            raise CommitTitleError(f"numeric pre-release identifier too large: {value!r}")
    return value


@functools.total_ordering
@dataclass(frozen=True)
class SemVer:
    """An immutable SemVer 2.0.0 version.

    ``prerelease`` is a tuple of dot-separated identifiers (``()`` for a final
    release).  Ordering follows SemVer section 11; build metadata is not kept.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_component("major", self.major)
        _check_component("minor", self.minor)
        _check_component("patch", self.patch)
        if type(self.prerelease) is not tuple:
            raise TypeError(
                f"prerelease must be a tuple of str, not {type(self.prerelease).__name__}"
            )
        for identifier in self.prerelease:
            _check_prerelease_id(identifier)

    @classmethod
    def parse(cls, text: object) -> SemVer:
        """Parse ``MAJOR.MINOR.PATCH[-pre][+build]``; no leading ``v`` is allowed."""
        if type(text) is not str:
            raise TypeError(f"version must be a str, not {type(text).__name__}")
        match = _SEMVER_RE.fullmatch(text)
        if match is None:
            raise CommitTitleError(f"not a SemVer 2.0.0 version: {text!r}")
        for group in ("major", "minor", "patch"):
            digits = match.group(group)
            if not _NUMERIC_RE.fullmatch(digits):
                raise CommitTitleError(f"leading zero in {group} component: {text!r}")
        pre = match.group("pre")
        identifiers = tuple(pre.split(".")) if pre is not None else ()
        for identifier in identifiers:
            if identifier.isdigit() and not _NUMERIC_RE.fullmatch(identifier):
                raise CommitTitleError(f"leading zero in pre-release identifier: {text!r}")
        try:
            return cls(
                int(match.group("major")),
                int(match.group("minor")),
                int(match.group("patch")),
                identifiers,
            )
        except (ValueError, TypeError) as exc:
            raise CommitTitleError(f"invalid version {text!r}: {exc}") from exc

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return base + "-" + ".".join(self.prerelease)
        return base

    def _key(self) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        idents = tuple(
            (0, int(item)) if item.isdigit() else (1, item) for item in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, idents)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() < other._key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit title.

    ``type`` is stored lower-case; ``scope`` is ``None`` when absent.
    """

    type: str
    scope: str | None
    description: str
    breaking: bool

    def __post_init__(self) -> None:
        if type(self.type) is not str:
            raise TypeError(f"type must be a str, not {type(self.type).__name__}")
        if not _TYPE_RE.fullmatch(self.type):
            raise CommitTitleError(f"invalid commit type: {self.type!r}")
        if self.scope is not None:
            if type(self.scope) is not str:
                raise TypeError(f"scope must be a str or None, not {type(self.scope).__name__}")
            if not _SCOPE_RE.fullmatch(self.scope):
                raise CommitTitleError(f"invalid commit scope: {self.scope!r}")
        if type(self.description) is not str:
            raise TypeError(
                f"description must be a str, not {type(self.description).__name__}"
            )
        if not _DESCRIPTION_RE.fullmatch(self.description):
            raise CommitTitleError(f"invalid commit description: {self.description!r}")
        if type(self.breaking) is not bool:
            raise TypeError(f"breaking must be a bool, not {type(self.breaking).__name__}")

    @property
    def bump(self) -> BumpLevel | None:
        """The bump this single commit requests, or ``None``."""
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type == "feat":
            return BumpLevel.MINOR
        if self.type in ("fix", "perf"):
            return BumpLevel.PATCH
        return None


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse one Conventional Commit title such as ``"feat(api)!: drop v1"``.

    Raises :class:`TypeError` if ``title`` is not a str and
    :class:`CommitTitleError` if it is not a well-formed title.
    """
    if type(title) is not str:
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    if "\n" in title or "\r" in title:
        raise CommitTitleError(f"commit title must be a single line: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitTitleError(f"not a Conventional Commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=match.group("breaking") is not None,
    )


def _as_items(values: object, what: str) -> list[object]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{what} must be an iterable of items, not {type(values).__name__}")
    return list(values)


def parse_commit_titles(titles: Iterable[str], *, strict: bool = True) -> tuple[ConventionalCommit, ...]:
    """Parse many titles, keeping input order.

    Every item must be a str (else :class:`TypeError`).  With ``strict=True``
    a malformed title raises :class:`CommitTitleError`; with ``strict=False``
    malformed titles are skipped.  ``strict`` must be a bool.
    """
    if type(strict) is not bool:
        raise TypeError(f"strict must be a bool, not {type(strict).__name__}")
    parsed: list[ConventionalCommit] = []
    for title in _as_items(titles, "titles"):
        try:
            parsed.append(parse_commit_title(title))
        except CommitTitleError:
            if strict:
                raise
    return tuple(parsed)


def bump_level(commits: Iterable[ConventionalCommit]) -> BumpLevel | None:
    """Return the largest bump requested by ``commits``, or ``None`` if none is.

    An empty input gives ``None``.  The result does not depend on input order.
    """
    level: BumpLevel | None = None
    for commit in _as_items(commits, "commits"):
        if type(commit) is not ConventionalCommit:
            raise TypeError(
                f"commits must hold ConventionalCommit items, not {type(commit).__name__}"
            )
        candidate = commit.bump
        if candidate is not None and (level is None or candidate > level):
            level = candidate
    return level


def _bumped_core(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    if level is BumpLevel.MAJOR:
        core = (current.major + 1, 0, 0)
    elif level is BumpLevel.MINOR:
        core = (current.major, current.minor + 1, 0)
    else:
        core = (current.major, current.minor, current.patch + 1)
    if any(part > MAX_COMPONENT for part in core):
        raise ValueError(f"bumped version exceeds {MAX_COMPONENT} in a component")
    return core


def _core_already_released(current: SemVer, level: BumpLevel) -> bool:
    """True when ``current`` is a pre-release whose core equals the bumped core."""
    if not current.prerelease:
        return False
    if level is BumpLevel.PATCH:
        return True
    if level is BumpLevel.MINOR:
        return current.patch == 0
    return current.minor == 0 and current.patch == 0


def next_version(
    current: SemVer | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> SemVer | None:
    """Return the version a release of ``titles`` on top of ``current`` should carry.

    ``current`` is a :class:`SemVer` or a SemVer string.  ``prerelease`` is an
    optional pre-release identifier (for example ``"rc"``) for the result;
    ``None`` means a final release.  Returns ``None`` when no title requests a
    bump (including when ``titles`` is empty).
    """
    if isinstance(current, str):
        version = SemVer.parse(current)
    elif type(current) is SemVer:
        version = current
    else:
        raise TypeError(f"current must be a SemVer or str, not {type(current).__name__}")
    if prerelease is not None:
        _check_prerelease_id(prerelease)
    commits = parse_commit_titles(titles, strict=strict)
    level = bump_level(commits)
    if level is None:
        return None

    if _core_already_released(version, level):
        core = (version.major, version.minor, version.patch)
    else:
        core = _bumped_core(version, level)

    if prerelease is None:
        return SemVer(*core)

    same_core = core == (version.major, version.minor, version.patch)
    if (
        same_core
        and len(version.prerelease) == 2
        and version.prerelease[0] == prerelease
        and version.prerelease[1].isdigit()
    ):
        counter = int(version.prerelease[1]) + 1
        if counter > MAX_COMPONENT:
            raise ValueError("pre-release counter exceeds maximum")
        return SemVer(*core, (prerelease, str(counter)))
    return SemVer(*core, (prerelease, "1"))
