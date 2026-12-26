"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`.  A message whose first line is not a
``type(scope)!: subject`` header is kept as a non-conventional commit.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a
base version and commit messages:

- any breaking change (``!`` or a ``BREAKING CHANGE:`` footer) bumps major,
- otherwise any ``feat`` bumps minor,
- otherwise any ``fix`` bumps patch,
- otherwise the version is unchanged.

Before 1.0.0 the public API is unstable, so every bump shifts down one level:
a breaking change bumps minor and a feature or fix bumps patch.

:func:`render_release_notes` renders Markdown grouped into :data:`SECTIONS`
order.  Entries within a section are sorted by scope then subject, so the
output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ConventionalCommit",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for a non-conventional commit, whose
    ``subject`` is its first line.  ``breaking_notes`` holds the text of each
    ``BREAKING CHANGE`` footer, or the subject when only ``!`` marks it.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit("", None, header, False, (), False)

    notes = _breaking_notes(lines[1:])
    bang = match.group("bang") is not None
    subject = match.group("subject").strip()
    if bang and not notes:
        notes = (subject,)
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=subject,
        breaking=bang or bool(notes),
        breaking_notes=notes,
        conventional=True,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for raw in body:
        line = raw.strip()
        footer = _BREAKING_FOOTER.match(line)
        if footer is not None:
            if current is not None:
                notes.append(" ".join(current))
            note = footer.group("note").strip()
            current = [note] if note else []
        elif current is not None and line and not _FOOTER_TOKEN.match(line):
            current.append(line)
        elif current is not None:
            notes.append(" ".join(current))
            current = None
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def bump_level(messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``messages``."""
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        return "major"
    if any(commit.type == "feat" for commit in commits):
        return "minor"
    if any(commit.type == "fix" for commit in commits):
        return "patch"
    return None


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` after ``messages``.

    Raises :class:`ValueError` when ``base_version`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid SemVer version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(messages)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[str, str]]] = {title: [] for title in SECTIONS}
    for commit in (parse_commit(message) for message in messages):
        scope = commit.scope or ""
        prefix = f"**{scope}:** " if scope else ""
        for note in commit.breaking_notes:
            sections[BREAKING_SECTION].append((scope, f"{prefix}{note}"))
        if commit.type == "feat":
            sections[FEATURES_SECTION].append((scope, f"{prefix}{commit.subject}"))
        elif commit.type == "fix":
            sections[FIXES_SECTION].append((scope, f"{prefix}{commit.subject}"))
        elif commit.conventional:
            sections[OTHER_SECTION].append((scope, f"{commit.type}: {prefix}{commit.subject}"))
        elif commit.subject:
            sections[OTHER_SECTION].append(("", commit.subject))

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(sections[title])
        if entries:
            lines += ["", f"### {title}", ""]
            lines += [f"- {text}" for _, text in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base_version``."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
