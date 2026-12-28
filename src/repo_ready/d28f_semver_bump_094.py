"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-094). Public API:

- ``Version``: frozen, validated SemVer value (major, minor, patch, prerelease).
- ``parse_version`` / ``format_version``: strict SemVer text <-> ``Version``.
- ``ParsedCommit`` / ``parse_commit_title``: conventional commit title parsing.
- ``BumpResult`` / ``next_version``: the computed bump for a list of titles.

Bump rules (per title, the strongest one wins):

- ``!`` after the type/scope (``feat!:``, ``fix(api)!:``) -> major.
- ``feat`` -> minor.
- ``fix`` or ``perf`` -> patch.
- any other well-formed type (``docs``, ``chore``, ...) -> no bump.

Malformed titles never change the bump; they are reported in ``malformed``
in input order. Non-string titles and invalid arguments raise ``TypeError``
or ``ValueError`` before any title is processed; error messages never echo
the input text.

Prerelease handling: when the current version is a prerelease, a release
bump follows the npm convention -- a patch release drops the prerelease and
keeps the core; a minor (major) bump keeps the core when its patch (minor and
patch) components are already zero. When ``prerelease`` is given, the target
is ``<core>-<label>.N``, where N increments if the current version is already
``<core>-<label>.N``, else starts at 1.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "BUMP_MAJOR",
    "BUMP_MINOR",
    "BUMP_NONE",
    "BUMP_PATCH",
    "BumpResult",
    "ParsedCommit",
    "Version",
    "format_version",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

BUMP_NONE = "none"
BUMP_PATCH = "patch"
BUMP_MINOR = "minor"
BUMP_MAJOR = "major"

_BUMP_RANK = {BUMP_NONE: 0, BUMP_PATCH: 1, BUMP_MINOR: 2, BUMP_MAJOR: 3}

_IDENT = r"[0-9A-Za-z-]+"
_NUMERIC_IDENT_RE = re.compile(r"0|[1-9][0-9]*")
_IDENT_RE = re.compile(_IDENT)
_SEMVER_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\r\n]*\S)"
)
_TYPE_BUMPS = {"feat": BUMP_MINOR, "fix": BUMP_PATCH, "perf": BUMP_PATCH}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. Build metadata is not modelled."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"Version.{name} must be an int")
            if value < 0:
                raise ValueError(f"Version.{name} must be >= 0")
        if type(self.prerelease) is not tuple:
            raise TypeError("Version.prerelease must be a tuple of str")
        for ident in self.prerelease:
            if type(ident) is not str:
                raise TypeError("Version.prerelease identifiers must be str")
            if not _IDENT_RE.fullmatch(ident):
                raise ValueError("Version.prerelease identifier is invalid")
            if ident.isdigit() and not _NUMERIC_IDENT_RE.fullmatch(ident):
                raise ValueError("Version.prerelease numeric identifier has a leading zero")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)


@dataclass(frozen=True)
class ParsedCommit:
    """A well-formed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``.

    ``commits`` are the well-formed titles in input order; ``malformed`` are the
    rejected titles in input order; ``bump`` is the strongest level found.
    """

    current: Version
    version: Version
    bump: str
    commits: tuple[ParsedCommit, ...]
    malformed: tuple[str, ...]


def parse_version(text: object) -> Version:
    """Parse strict SemVer 2.0.0 text (optional prerelease and build metadata)."""
    if type(text) is not str:
        raise TypeError("version must be a str")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError("version is not valid SemVer 2.0.0")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre = match.group(4)
    prerelease = tuple(pre.split(".")) if pre is not None else ()
    return Version(major, minor, patch, prerelease)


def format_version(version: Version) -> str:
    """Render a ``Version`` as SemVer text."""
    if type(version) is not Version:
        raise TypeError("version must be a Version")
    text = f"{version.major}.{version.minor}.{version.patch}"
    if version.prerelease:
        text += "-" + ".".join(version.prerelease)
    return text


def parse_commit_title(title: object) -> ParsedCommit | None:
    """Parse ``type(scope)!: description``; return ``None`` if malformed."""
    if type(title) is not str:
        raise TypeError("title must be a str")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return None
    return ParsedCommit(
        type=match.group("type"),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
        description=match.group("description"),
    )


def _title_bump(commit: ParsedCommit) -> str:
    if commit.breaking:
        return BUMP_MAJOR
    return _TYPE_BUMPS.get(commit.type, BUMP_NONE)


def _release_target(current: Version, bump: str) -> Version:
    major, minor, patch = current.core
    if current.prerelease:
        # Npm-style: the core of a prerelease is already the pending release
        # when the remaining lower components are zero.
        if bump == BUMP_PATCH:
            return Version(major, minor, patch)
        if bump == BUMP_MINOR and patch == 0:
            return Version(major, minor, patch)
        if bump == BUMP_MAJOR and minor == 0 and patch == 0:
            return Version(major, minor, patch)
    if bump == BUMP_MAJOR:
        return Version(major + 1, 0, 0)
    if bump == BUMP_MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _validate_label(label: object) -> str:
    if type(label) is not str:
        raise TypeError("prerelease must be a str or None")
    if not _IDENT_RE.fullmatch(label) or label.isdigit():
        raise ValueError("prerelease must be a non-numeric identifier of [0-9A-Za-z-]")
    return label


def next_version(
    current: Union[Version, str],
    titles: Iterable[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version for ``current`` given commit ``titles``.

    With no releasable commit (no feat/fix/perf/breaking title) the version is
    returned unchanged with ``bump == "none"``. ``prerelease`` is an optional
    label such as ``"rc"``; ``None`` means a plain release.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif type(current) is not Version:
        raise TypeError("current must be a Version or str")
    if titles is None or isinstance(titles, (str, bytes, bytearray)):
        raise TypeError("titles must be an iterable of str, not a single string")
    if not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str")
    label = None if prerelease is None else _validate_label(prerelease)

    commits: list[ParsedCommit] = []
    malformed: list[str] = []
    for title in titles:
        if type(title) is not str:
            raise TypeError("every title must be a str")
        parsed = parse_commit_title(title)
        if parsed is None:
            malformed.append(title)
        else:
            commits.append(parsed)

    bump = BUMP_NONE
    for commit in commits:
        level = _title_bump(commit)
        if _BUMP_RANK[level] > _BUMP_RANK[bump]:
            bump = level

    if bump == BUMP_NONE:
        version = current
    else:
        target = _release_target(current, bump)
        if label is None:
            version = target
        else:
            number = 1
            pre = current.prerelease
            if (
                len(pre) == 2
                and pre[0] == label
                and pre[1].isdigit()
                and _NUMERIC_IDENT_RE.fullmatch(pre[1])
                and current.core == target.core
            ):
                number = int(pre[1]) + 1
            version = Version(target.major, target.minor, target.patch, (label, str(number)))

    return BumpResult(
        current=current,
        version=version,
        bump=bump,
        commits=tuple(commits),
        malformed=tuple(malformed),
    )
