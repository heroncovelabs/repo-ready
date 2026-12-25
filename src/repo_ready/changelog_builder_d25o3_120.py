"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject``; scope and ``!`` are
  optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer line in
  the body also marks the commit as breaking.  Messages whose header does not
  match are kept as non-conventional commits so they still reach the notes.
- :func:`bump_level` and :func:`next_version` derive the next ``X.Y.Z``
  version.  Breaking changes bump major, ``feat`` bumps minor and ``fix`` or
  ``perf`` bump patch.  Before 1.0.0 the public API is unstable, so a breaking
  change bumps minor instead of major.  When nothing warrants a release the
  base version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order, each commit lands in exactly one section, empty
  sections are omitted and entries are sorted by scope then subject, so the
  output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "PATCH_TYPES",
    "SECTIONS",
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Commit types that warrant a patch release on their own.
PATCH_TYPES: tuple[str, ...] = ("fix", "perf")

#: Release-notes section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or ``None`` when there is no footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` into a :class:`Commit`; never raises on bad input."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    note = _breaking_note(lines[1:])
    return Commit(
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining its continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line.strip())
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the SemVer bump the commits call for, or ``None`` for no release."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type in PATCH_TYPES and level is None:
            level = PATCH
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` (``X.Y.Z``, optional ``v``) for ``commits``.

    Raises :class:`ValueError` when ``base`` is not a plain SemVer version.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"not a SemVer version: {base!r}")
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))
    level = bump_level(commits)
    if level == MAJOR and major == 0:
        level = MINOR
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.breaking_note:
        text = f"{text} - {commit.breaking_note}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version`` grouped by :data:`SECTIONS`."""
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)
    lines = [f"## {version}", ""]
    for title in SECTIONS:
        entries = sorted((c.scope or "", c.subject, _entry(c)) for c in grouped[title])
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(entry for _, _, entry in entries)
        lines.append("")
    if len(lines) == 2:
        lines.extend(["_No notable changes._", ""])
    return "\n".join(lines)
