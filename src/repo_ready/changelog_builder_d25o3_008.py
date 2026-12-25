"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
match the specification are kept as non-conventional commits so they can
still be listed.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR;
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` bumps PATCH;
- otherwise the version is unchanged.

While the major version is ``0`` (pre-1.0 development) a breaking change
bumps MINOR instead of MAJOR, so a project never leaves ``0.x`` implicitly.

``render_release_notes`` groups commits into Markdown sections in a fixed
order (breaking changes, features, fixes, other changes).  Each commit is
listed exactly once and entries within a section are sorted, so the output
depends only on the set of commits, not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that are not Conventional Commits; their
    ``subject`` is the first non-empty line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    footer_description = _breaking_footer(lines[1:])
    breaking = match.group("bang") is not None or footer_description is not None
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=breaking,
        breaking_description=footer_description or None,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The description may continue on following lines until a blank line or
    the next footer token.  An empty description yields ``""``.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version {version!r}; expected MAJOR.MINOR.PATCH")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(base_version: str, commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no release."""
    major, _, _ = _parse_version(base_version)
    parsed = _coerce(commits)
    if any(commit.breaking for commit in parsed):
        return "minor" if major == 0 else "major"
    if any(commit.type == "feat" for commit in parsed):
        return "minor"
    if any(commit.type == "fix" for commit in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``."""
    major, minor, patch = _parse_version(base_version)
    bump = determine_bump(base_version, commits)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    elif section == "other" and commit.is_conventional:
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[str | Commit], *, date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    lines = [heading]
    for key, title in _SECTIONS:
        if not grouped[key]:
            continue
        entries = sorted(_entry(commit, key) for commit in grouped[key])
        lines.extend(["", f"### {title}", "", *entries])
    if len(lines) == 1:
        lines.extend(["", "No notable changes."])
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, commits: Iterable[str | Commit], *, date: str | None = None
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return Release(
        version=version,
        bump=determine_bump(base_version, parsed),
        notes=render_release_notes(version, parsed, date=date),
    )
