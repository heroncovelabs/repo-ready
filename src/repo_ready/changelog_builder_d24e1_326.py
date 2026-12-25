"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
and/or ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers).  Messages whose
header does not match the specification are kept as non-conventional commits
so they can still be listed in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version:

- any breaking change bumps MAJOR;
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` or ``perf`` bumps PATCH;
- otherwise the base version is returned unchanged.

While MAJOR is ``0`` the public API is not considered stable, so a breaking
change bumps MINOR instead of MAJOR (``0.4.2`` -> ``0.5.0``); features and
fixes follow the normal rules.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries within a
section are sorted by scope and subject so the output depends only on the set
of commits, not on their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``conventional`` is ``False`` when the header does not follow the
    specification; ``type`` is then empty and ``subject`` holds the raw
    header line.  ``breaking_notes`` holds the text of each breaking-change
    footer, in message order.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, breaking=False, conventional=False
        )

    notes = _breaking_notes(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, including continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for raw in lines:
        line = raw.strip()
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            current = [footer.group("text").strip()]
            notes.append("")
        elif current is not None and line and not _FOOTER_TOKEN_RE.match(line):
            current.append(line)
        else:
            current = None
            continue
        notes[-1] = " ".join(part for part in current if part)
    return tuple(note for note in notes if note)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` (``X.Y.Z``, optional ``v``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = [c for c in _coerce(commits) if c.conventional]
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in parsed):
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
    label = commit.scope
    if _section(commit) == "Other Changes" and commit.conventional:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    line = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    notes = [f"  - {note}" for note in commit.breaking_notes if note != commit.subject]
    return "\n".join([line, *notes])


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    title = f"## {version} ({date})" if date else f"## {version}"
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    parts = [title]
    for name in _SECTIONS:
        entries = sorted(
            grouped[name], key=lambda c: (c.scope or "", c.subject, c.type)
        )
        if entries:
            parts.append(f"### {name}")
            parts.append("\n".join(_entry(c) for c in entries))
    if len(parts) == 1:
        parts.append("No notable changes.")
    return "\n\n".join(parts) + "\n"
