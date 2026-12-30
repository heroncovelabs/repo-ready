"""Next SemVer 2.0.0 version from conventional commit titles (variant d30a-054).

The module is pure standard library and deterministic: the same current
version and the same commit titles always produce the same result, and the
order of the commit titles does not matter.

Bump rules
----------
- A commit whose type is ``feat`` requests a ``minor`` bump.
- A commit whose type is ``fix`` or ``perf`` requests a ``patch`` bump.
- Any other well-formed commit type (``docs``, ``chore``, ``ci`` ...) requests
  no bump.
- A breaking change (``type(scope)!:`` in the title, or a
  ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer in the body) requests a
  ``major`` bump whatever the type.
- The strongest request wins: ``major`` > ``minor`` > ``patch`` > ``none``.

Pre-release handling follows the usual npm ``semver`` conventions: when the
current version is a pre-release of ``X.Y.Z`` and the bump would not move the
core past ``X.Y.Z``, the core is kept and the pre-release is dropped (for
example ``1.2.0-rc.1`` + ``fix`` gives ``1.2.0``).  When a pre-release channel
identifier such as ``"rc"`` is requested, the result is ``core-rc.N`` where
``N`` continues the counter of the current pre-release on the same channel and
starts at ``1`` otherwise.

Malformed input is rejected with :class:`SemverBumpError` (or a subclass);
wrong Python types raise :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal, Optional, Sequence, Union

__all__ = [
    "BUMP_LEVELS",
    "BumpLevel",
    "CommitBump",
    "CommitTitleError",
    "CommitTitleParseError",
    "InvalidVersionError",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "plan_bump",
]

BumpLevel = Literal["none", "patch", "minor", "major"]
BUMP_LEVELS: Final[tuple[BumpLevel, ...]] = ("none", "patch", "minor", "major")
_BUMP_RANK: Final[dict[str, int]] = {level: rank for rank, level in enumerate(BUMP_LEVELS)}

_TYPE_BUMPS: Final[dict[str, BumpLevel]] = {
    "feat": "minor",
    "fix": "patch",
    "perf": "patch",
}

_VERSION_RE: Final = re.compile(
    r"^(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z"
)
_TITLE_RE: Final = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?: (?P<description>\S[^\r\n]*)\Z"
)
_FOOTER_RE: Final = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)
_CHANNEL_RE: Final = re.compile(r"[A-Za-z][0-9A-Za-z-]*\Z")
_NUMERIC_RE: Final = re.compile(r"(?:0|[1-9][0-9]*)\Z")


class SemverBumpError(ValueError):
    """Base class for invalid version or commit input."""


class InvalidVersionError(SemverBumpError):
    """A version string is not a valid SemVer 2.0.0 version."""


class CommitTitleError(SemverBumpError):
    """A commit title is not a well-formed conventional commit title."""


# Kept as an alias so callers can catch either name.
CommitTitleParseError = CommitTitleError


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version.  Build metadata is not stored.

    ``prerelease`` holds the dot-separated pre-release identifiers, e.g.
    ``("rc", "1")``; an empty tuple means a final release.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise InvalidVersionError(f"{name} must be >= 0, got {value}")
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple of str")
        for identifier in self.prerelease:
            if type(identifier) is not str:
                raise TypeError("prerelease identifiers must be str")
            if not _is_valid_identifier(identifier):
                raise InvalidVersionError(f"invalid pre-release identifier: {identifier!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text

    def _precedence(self) -> tuple[tuple[int, int, int], tuple[int, tuple[tuple[int, int, str], ...]]]:
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return core, (1, ())
        parts = []
        for identifier in self.prerelease:
            if _NUMERIC_RE.match(identifier):
                parts.append((0, int(identifier), ""))
            else:
                parts.append((1, 0, identifier))
        return core, (0, tuple(parts))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() < other._precedence()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() <= other._precedence()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() > other._precedence()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() >= other._precedence()


@dataclass(frozen=True)
class ParsedCommit:
    """A conventional commit title split into its parts."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool
    bump: BumpLevel


@dataclass(frozen=True)
class CommitBump:
    """The bump requested by one commit, with its position in the input."""

    index: int
    commit: ParsedCommit


def parse_version(text: str) -> Version:
    """Parse a SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``.

    A leading ``v`` is not accepted.  Build metadata is validated and dropped.
    """
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise InvalidVersionError(f"not a SemVer 2.0.0 version: {text!r}")
    prerelease = match.group("prerelease")
    return Version(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
    )


def parse_commit_title(title: str, body: Optional[str] = None) -> ParsedCommit:
    """Parse a conventional commit ``title`` and optional ``body``.

    ``body`` may be omitted (``None``); when given it is scanned for a
    ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer.
    """
    if type(title) is not str:
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    if body is not None and type(body) is not str:
        raise TypeError(f"body must be a str or None, not {type(body).__name__}")
    match = _TITLE_RE.match(title)
    if match is None:
        raise CommitTitleError(f"not a conventional commit title: {title!r}")
    commit_type = match.group("type").lower()
    breaking = match.group("breaking") is not None or (
        body is not None and _FOOTER_RE.search(body) is not None
    )
    if breaking:
        bump: BumpLevel = "major"
    else:
        bump = _TYPE_BUMPS.get(commit_type, "none")
    return ParsedCommit(
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("description").rstrip(),
        breaking=breaking,
        bump=bump,
    )


def plan_bump(
    commit_titles: Sequence[str],
    bodies: Optional[Sequence[Optional[str]]] = None,
) -> tuple[CommitBump, ...]:
    """Parse every commit and return one :class:`CommitBump` per input, in input order.

    ``bodies``, when given, must have the same length as ``commit_titles``;
    each entry is the body for the title at the same position (or ``None``).
    Every record is validated before any result is returned.
    """
    titles = _check_sequence(commit_titles, "commit_titles")
    if bodies is None:
        body_list: list[Optional[str]] = [None] * len(titles)
    else:
        body_list = list(_check_sequence(bodies, "bodies"))
        if len(body_list) != len(titles):
            raise SemverBumpError(
                f"bodies has {len(body_list)} entries but commit_titles has {len(titles)}"
            )
    results = []
    for index, (title, body) in enumerate(zip(titles, body_list)):
        try:
            commit = parse_commit_title(title, body)
        except SemverBumpError as exc:
            raise CommitTitleError(f"commit {index}: {exc}") from None
        results.append(CommitBump(index=index, commit=commit))
    return tuple(results)


def next_version(
    current: Union[str, Version],
    commit_titles: Sequence[str],
    *,
    bodies: Optional[Sequence[Optional[str]]] = None,
    prerelease: Optional[str] = None,
) -> Optional[Version]:
    """Return the next version for ``current`` given the commit titles.

    Returns ``None`` when no commit requests a bump.  ``prerelease`` names a
    pre-release channel (for example ``"rc"``) and produces ``core-rc.N``.
    """
    if not isinstance(current, (str, Version)):
        raise TypeError(f"current must be a str or Version, not {type(current).__name__}")
    base = current if isinstance(current, Version) else parse_version(current)
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
        if not _CHANNEL_RE.match(prerelease):
            raise InvalidVersionError(f"invalid pre-release channel: {prerelease!r}")

    plan = plan_bump(commit_titles, bodies)
    level = max((item.commit.bump for item in plan), key=_BUMP_RANK.__getitem__, default="none")
    if level == "none":
        return None

    core = _bumped_core(base, level)
    if prerelease is None:
        return Version(*core)

    counter = 1
    if (
        core == (base.major, base.minor, base.patch)
        and len(base.prerelease) == 2
        and base.prerelease[0] == prerelease
        and _NUMERIC_RE.match(base.prerelease[1])
    ):
        counter = int(base.prerelease[1]) + 1
    return Version(*core, prerelease=(prerelease, str(counter)))


def _bumped_core(base: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = base.major, base.minor, base.patch
    pre = bool(base.prerelease)
    if level == "major":
        if pre and minor == 0 and patch == 0:
            return major, minor, patch
        return major + 1, 0, 0
    if level == "minor":
        if pre and patch == 0:
            return major, minor, patch
        return major, minor + 1, 0
    # patch
    if pre:
        return major, minor, patch
    return major, minor, patch + 1


def _check_sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, not {type(value).__name__}")
    return value  # type: ignore[return-value]


def _is_valid_identifier(identifier: str) -> bool:
    if not identifier or not re.fullmatch(r"[0-9A-Za-z-]+", identifier):
        return False
    if identifier.isdigit():
        return identifier == "0" or not identifier.startswith("0")
    return True
