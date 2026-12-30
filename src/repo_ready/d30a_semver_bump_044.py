"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Pure standard library.  The public API is:

- :func:`parse_version` / :class:`SemVer` - strict SemVer 2.0.0 parsing and
  rendering (build metadata is kept on the value but ignored for precedence
  and for the bumped result).
- :func:`parse_commit_title` / :class:`CommitTitle` - one Conventional Commit
  header ``type(scope)!: description``.
- :func:`analyze_titles` / :class:`BumpReport` - the required bump for a
  sequence of titles, together with the titles that were ignored.
- :func:`determine_bump` - shorthand for ``analyze_titles(...).bump``.
- :func:`next_version` - the next version string for a current version.

Bump rules: a breaking title (``!`` marker) requires a ``major`` bump, a
``feat`` title a ``minor`` bump, and ``fix``, ``perf`` and ``revert`` titles
a ``patch`` bump.  Other types (``docs``, ``chore``, ...) and titles that do
not parse are ignored.  The result does not depend on the order of titles.

Pre-release handling follows npm's ``semver.inc``: a pre-release current
version ``X.Y.Z-pre`` is a pending release of ``X.Y.Z``.  A ``major`` bump
on ``X.0.0-pre`` and a ``minor`` bump on ``X.Y.0-pre`` finalise to the
pending release instead of moving further, and a ``patch`` bump or no bump
on any pre-release finalises to ``X.Y.Z``.  An explicit ``prerelease``
identifier (for example ``"rc.1"``) is appended to the result instead.

Invalid arguments raise ``TypeError`` when of the wrong type and
``ValueError`` when the value is of the right type but malformed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "BumpReport",
    "CommitTitle",
    "SemVer",
    "analyze_titles",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

Bump = Literal["major", "minor", "patch", "none"]

_BUMP_ORDER: dict[str, int] = {"none": 0, "patch": 1, "minor": 2, "major": 3}
_TYPE_BUMPS: dict[str, str] = {"feat": "minor", "fix": "patch", "perf": "patch", "revert": "patch"}

_NUMERIC_RE = r"0|[1-9][0-9]*"
_IDENT_RE = re.compile(r"[0-9A-Za-z-]+")
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC_RE})\.(?P<minor>{_NUMERIC_RE})\.(?P<patch>{_NUMERIC_RE})"
    r"(?:-(?P<prerelease>[0-9A-Za-z.-]+))?"
    r"(?:\+(?P<build>[0-9A-Za-z.-]+))?"
)
# ``type(scope)!: description``; the scope may be blank (treated as absent).
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<description>\S.*)"
)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _check_identifiers(text: str, name: str) -> tuple[str, ...]:
    """Split and validate a dot-separated SemVer identifier list."""
    if text == "":
        raise ValueError(f"{name} must not be empty")
    parts = tuple(text.split("."))
    for part in parts:
        if not _IDENT_RE.fullmatch(part):
            raise ValueError(f"invalid {name} identifier: {part!r}")
    return parts


def _check_prerelease(parts: str | tuple[str, ...]) -> tuple[str, ...]:
    """Validate pre-release identifiers given as text or as a tuple."""
    if isinstance(parts, str):
        parts = _check_identifiers(parts, "pre-release")
    for part in parts:
        if not _IDENT_RE.fullmatch(part):
            raise ValueError(f"invalid pre-release identifier: {part!r}")
        if part.isdigit() and len(part) > 1 and part[0] == "0":
            raise ValueError(f"numeric pre-release identifier has a leading zero: {part!r}")
    return parts


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version.

    ``prerelease`` and ``build`` are tuples of dot-separated identifiers;
    both are empty when absent.  Integer fields must be non-negative ``int``
    values (``bool`` is rejected).
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(p, str) for p in value):
                raise TypeError(f"{name} must be a tuple of str")
            for part in value:
                if not _IDENT_RE.fullmatch(part):
                    raise ValueError(f"invalid {name} identifier: {part!r}")
            if name == "prerelease" and value:
                _check_prerelease(value)

    @property
    def core(self) -> str:
        """Return ``MAJOR.MINOR.PATCH`` without pre-release or build metadata."""
        return f"{self.major}.{self.minor}.{self.patch}"

    def __str__(self) -> str:
        text = self.core
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``.

    No leading ``v`` and no surrounding whitespace are accepted.  Raises
    ``TypeError`` for a non-string and ``ValueError`` for malformed text.
    """
    _check_text(text, "version")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=_check_prerelease(prerelease) if prerelease is not None else (),
        build=_check_identifiers(build, "build") if build is not None else (),
    )


@dataclass(frozen=True)
class CommitTitle:
    """A parsed Conventional Commit header.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent or blank, and
    ``breaking`` is true when the header carries a ``!`` marker.
    """

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        for name in ("type", "description"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a str, not {type(value).__name__}")
        if not _TITLE_RE.fullmatch(f"{self.type}: {self.description}"):
            raise ValueError(f"invalid commit type or description: {self.type!r}, {self.description!r}")
        if self.type != self.type.lower():
            raise ValueError(f"commit type must be lower-case: {self.type!r}")
        if self.description != self.description.strip():
            raise ValueError("commit description must not have surrounding whitespace")
        if self.scope is not None and not isinstance(self.scope, str):
            raise TypeError(f"scope must be a str or None, not {type(self.scope).__name__}")
        if not isinstance(self.breaking, bool):
            raise TypeError(f"breaking must be a bool, not {type(self.breaking).__name__}")

    @property
    def bump(self) -> Bump:
        """Return the bump this title requires on its own."""
        if self.breaking:
            return "major"
        return _TYPE_BUMPS.get(self.type, "none")  # type: ignore[return-value]


def parse_commit_title(title: str) -> CommitTitle:
    """Parse one Conventional Commit title.

    Surrounding whitespace is ignored.  Raises ``TypeError`` for a
    non-string and ``ValueError`` when the title is not a single-line
    conventional header.
    """
    _check_text(title, "title")
    header = title.strip()
    match = _TITLE_RE.fullmatch(header)
    if match is None:
        raise ValueError(f"not a conventional commit title: {title!r}")
    scope = (match.group("scope") or "").strip() or None
    return CommitTitle(
        type=match.group("type").lower(),
        description=match.group("description").strip(),
        scope=scope,
        breaking=match.group("bang") is not None,
    )


@dataclass(frozen=True)
class BumpReport:
    """The outcome of :func:`analyze_titles`.

    ``bump`` is the highest bump required (``"none"`` when nothing applies).
    ``counted`` holds the parsed titles that contributed a bump, and
    ``ignored`` the input strings that are not conventional titles, both in
    input order.  Conventional titles of types that need no bump (such as
    ``docs``) are neither counted nor ignored.
    """

    bump: Bump
    counted: tuple[CommitTitle, ...] = ()
    ignored: tuple[str, ...] = ()


def analyze_titles(titles: Iterable[str | CommitTitle]) -> BumpReport:
    """Return the bump required by ``titles``.

    Items may be strings or :class:`CommitTitle` values.  Strings that are
    not conventional titles are reported in ``ignored`` rather than raising;
    any other item type raises ``TypeError``.  ``titles`` itself must be an
    iterable that is not a string, bytes or ``None``.
    """
    if titles is None or isinstance(titles, (str, bytes, bytearray)):
        raise TypeError("titles must be an iterable of commit titles, not a string or None")
    try:
        iterator = iter(titles)
    except TypeError:
        raise TypeError("titles must be an iterable of commit titles") from None

    parsed: list[CommitTitle] = []
    ignored: list[str] = []
    for item in iterator:
        if isinstance(item, CommitTitle):
            parsed.append(item)
        elif isinstance(item, str):
            try:
                parsed.append(parse_commit_title(item))
            except ValueError:
                ignored.append(item)
        else:
            raise TypeError(f"commit title must be a str or CommitTitle, not {type(item).__name__}")

    counted = tuple(t for t in parsed if t.bump != "none")
    bump: Bump = "none"
    for title in counted:
        if _BUMP_ORDER[title.bump] > _BUMP_ORDER[bump]:
            bump = title.bump
    return BumpReport(
        bump=bump,
        counted=counted,
        ignored=tuple(ignored),
    )


def determine_bump(titles: Iterable[str | CommitTitle]) -> Bump:
    """Return the highest bump required by ``titles`` (see :func:`analyze_titles`)."""
    return analyze_titles(titles).bump


def _bumped(base: SemVer, bump: Bump) -> SemVer:
    if bump == "major":
        return SemVer(base.major + 1, 0, 0)
    if bump == "minor":
        return SemVer(base.major, base.minor + 1, 0)
    if bump == "patch":
        return SemVer(base.major, base.minor, base.patch + 1)
    return SemVer(base.major, base.minor, base.patch)


def next_version(
    current: str | SemVer,
    titles: Iterable[str | CommitTitle],
    prerelease: str | None = None,
) -> str:
    """Return the next version after ``current`` for the given commit ``titles``.

    ``current`` is a SemVer string or :class:`SemVer`.  ``prerelease`` is
    ``None`` (no pre-release) or a valid dot-separated pre-release
    identifier such as ``"rc.1"``; an empty string is rejected.  Build
    metadata of ``current`` is dropped.

    With a pre-release ``X.Y.Z-pre`` as ``current`` the pending release
    ``X.Y.Z`` is used as described in the module docstring.
    """
    if isinstance(current, SemVer):
        base = current
    elif isinstance(current, str):
        base = parse_version(current)
    else:
        raise TypeError(f"current must be a str or SemVer, not {type(current).__name__}")
    if prerelease is not None:
        _check_text(prerelease, "prerelease")
        _check_prerelease(prerelease)

    bump = determine_bump(titles)
    release = SemVer(base.major, base.minor, base.patch)
    if base.prerelease:
        if (
            (bump == "major" and base.minor == 0 and base.patch == 0)
            or (bump == "minor" and base.patch == 0)
            or bump in ("patch", "none")
        ):
            target = release
        else:
            target = _bumped(release, bump)
    else:
        target = _bumped(release, bump)

    if prerelease is None:
        return target.core
    return f"{target.core}-{prerelease}"
