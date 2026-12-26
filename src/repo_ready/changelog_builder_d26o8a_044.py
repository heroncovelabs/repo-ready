"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ specification:
``type``, optional ``(scope)``, the breaking ``!`` marker, the subject and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages whose header does
not follow the convention are still returned, with ``type`` set to ``None``, so
they can be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps PATCH;
- before 1.0.0 (``0.y.z``) the public API is not yet stable, so a breaking
  change bumps MINOR instead of MAJOR;
- commits of any other type leave the version unchanged.

``render_release_notes`` emits grouped Markdown sections in a fixed order
(Breaking Changes, Features, Bug Fixes, Other Changes).  Entries keep the input
order within each section and empty sections are omitted, so the same input
always produces byte-identical output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message; ``type`` is ``None`` for non-conventional ones."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, breaking=False, breaking_notes=())

    notes = _breaking_footers(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_footers(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for line in lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            if current is not None:
                notes.append(" ".join(current))
            current = [footer.group("text").strip()]
        elif current is not None and line.strip() and not _FOOTER_TOKEN_RE.match(line):
            current.append(line.strip())
        elif current is not None:
            notes.append(" ".join(current))
            current = None
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (ignoring 0.x rules)."""
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after ``base_version``."""
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    level = bump_level(parse_commit(message) for message in messages)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in (parse_commit(message) for message in messages):
        if not commit.subject:
            continue
        if commit.breaking:
            for note in commit.breaking_notes or (commit.subject,):
                sections["breaking"].append(_entry(commit.scope, note))
        group = commit.type if commit.type in ("feat", "fix") else "other"
        sections[group].append(_entry(commit.scope, commit.subject))

    heading = f"## {version} - {date}" if date else f"## {version}"
    blocks = [heading]
    for key, title in _SECTIONS:
        if sections[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(sections[key]))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base_version``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages, date)
