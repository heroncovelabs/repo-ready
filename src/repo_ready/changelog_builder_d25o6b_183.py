"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns a commit message into a :class:`Commit`.  The
  header must look like ``type(scope)!: subject`` (scope and ``!`` optional).
  A ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer also marks the commit
  as breaking and supplies its note.  Messages whose header does not match are
  kept as non-conventional commits rather than rejected.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (optionally
  prefixed with ``v``, which is preserved) from a list of commits.  From 1.0.0
  on, breaking changes bump major, ``feat`` bumps minor and ``fix`` bumps
  patch.  Before 1.0.0 the public API is unstable, so breaking changes bump
  minor instead of major.  Any other commits leave the version unchanged.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order, empty sections are omitted, and entries are sorted
  by scope then text so identical inputs always yield identical output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTIONS",
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*?)\s*$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?::[ \t]| #)")
_VERSION = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` is the
    ``BREAKING CHANGE`` footer text, or ``None`` when there is no footer.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    note = _breaking_note(lines[1:])
    match = _HEADER.match(header)
    if match is None:
        return Commit(
            type="",
            scope=None,
            subject=header,
            breaking=note is not None,
            breaking_note=note,
            conventional=False,
        )
    scope = (match.group("scope") or "").strip() or None
    return Commit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text found in ``lines``, if any.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note")] if match.group("note") else []
        for follow in lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(parts)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the SemVer level the commits call for, before any pre-1.0 rule.
    """
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version that follows ``base`` given ``commits``."""
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_note:
        text = commit.breaking_note
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Breaking commits are listed only under :data:`BREAKING`.  The heading
    carries ``date`` when given.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)
    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for section in SECTIONS:
        entries = sorted((commit.scope or "", _entry(commit)) for commit in grouped[section])
        if entries:
            blocks.append(f"### {section}\n\n" + "\n".join(entry for _, entry in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
