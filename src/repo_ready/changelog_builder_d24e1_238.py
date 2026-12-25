"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope,
breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
follow the convention are kept as non-conventional commits rather than
rejected, so they still appear in the release notes.

``next_version`` derives the next semantic version from a base version:

- any breaking change bumps MAJOR, a ``feat`` bumps MINOR and every other
  commit bumps PATCH;
- before 1.0.0 (``0.y.z``) the public API is not yet stable, so a breaking
  change bumps MINOR and everything else bumps PATCH;
- an empty commit list leaves the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order).  Each commit appears
in exactly one section, empty sections are omitted and commits keep their
input order, so the same input always renders the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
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
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is ``None`` for a non-conventional message; its ``subject`` is
    then the stripped first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, joining continuation lines."""
    notes: list[list[str]] = []
    in_footer = False
    for line in lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            notes.append([footer.group("note").strip()])
            in_footer = True
        elif in_footer and line.strip() and not _FOOTER_TOKEN_RE.match(line):
            notes[-1].append(line.strip())
        else:
            in_footer = False
    joined = (" ".join(part for part in parts if part) for parts in notes)
    return tuple(note for note in joined if note)


def _parse_all(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse every non-blank message, preserving input order."""
    return [parse_commit(message) for message in messages if message.strip()]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def bump_level(base: str, messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no commits."""
    major, _, _ = _parse_version(base)
    commits = _parse_all(messages)
    if not commits:
        return None
    if any(commit.breaking for commit in commits):
        return "major" if major > 0 else "minor"
    if major > 0 and any(commit.type == "feat" for commit in commits):
        return "minor"
    return "patch"


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base`` given commit ``messages``."""
    major, minor, patch = _parse_version(base)
    level = bump_level(base, messages)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.type is not None:
        text = f"{commit.type}: {text}"
    lines = [f"- {text}"]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return "\n".join(lines)


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _parse_all(messages):
        section = _section_of(commit)
        grouped[section].append(_entry(commit, section))

    parts = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            parts.append(f"### {title}\n\n" + "\n".join(grouped[key]))
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"


def build_release(base: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base``."""
    commits = list(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits)
