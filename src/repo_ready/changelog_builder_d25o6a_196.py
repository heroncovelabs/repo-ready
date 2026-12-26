"""Parse Conventional Commits and build deterministic SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns a raw commit message into a
  :class:`ConventionalCommit`.  The header must look like
  ``type(scope)!: subject``; the scope and ``!`` are optional.  A
  ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks the commit
  as breaking and its text becomes the :attr:`ConventionalCommit.breaking_note`.
  Messages whose header does not match are kept as non-conventional commits:
  they appear under "Other Changes" and never bump the version.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor and ``fix`` bumps patch.  Before
  1.0.0 the bump shifts down one level: breaking changes bump minor and
  ``feat``/``fix`` bump patch.  Without any releasable commit the base version
  is returned unchanged.
- :func:`render_release_notes` renders Markdown grouped in :data:`SECTIONS`
  order.  Entries are sorted by scope and subject, so the output does not
  depend on commit order.
- :func:`build_release` combines all three for a list of raw messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a raw commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_note(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` when absent.

    The note continues over following lines until a blank line or another
    footer token.  An empty string means the footer was present without text.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = None
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the version following ``base`` after ``commits``."""
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {prefix}{commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject.lower(), commit.subject)


def render_release_notes(version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` grouped by section."""
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    blocks = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=_sort_key)
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(_entry(commit) for commit in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for raw commit ``messages``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return version, render_release_notes(version, commits)
