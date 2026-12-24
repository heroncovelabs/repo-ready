"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`; the header must look like ``type(scope)!: subject`` where the
scope and ``!`` are optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer in the body also marks the commit as breaking and its text is kept as
a note.  Messages that do not follow the format are still accepted: they come
back with ``conventional=False`` and never affect the version.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is preserved):

- a breaking change bumps the major version, or the minor version while the
  base is ``0.x`` (pre-1.0 releases make no compatibility promise);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

:func:`render_release_notes` renders Markdown grouped into
:data:`SECTIONS` order.  Entries are sorted by scope (unscoped first) and then
subject, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTIONS",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>.*)$")
_FOOTER_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)")
_VERSION = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent; ``type`` is lower-cased.
    ``notes`` holds the text of each ``BREAKING CHANGE`` footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    notes: tuple[str, ...] = ()
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse ``message``; non-conventional messages keep only their first line."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, conventional=False)
    scope = match.group("scope")
    notes = _breaking_notes(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        notes=notes,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for line in body:
        footer = _BREAKING_FOOTER.match(line)
        if footer:
            notes.append([footer.group("text").strip()])
            collecting = True
        elif collecting and line.strip() and not _FOOTER_TOKEN.match(line):
            notes[-1].append(line.strip())
        else:
            collecting = False
    return tuple(" ".join(part for part in parts if part) for parts in notes)


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base`` given the commit ``messages``."""
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif any(commit.type == "feat" for commit in commits):
        minor, patch = minor + 1, 0
    elif any(commit.type in _PATCH_TYPES for commit in commits):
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


def _entry(commit: Commit) -> list[str]:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {scope}{commit.subject}"]
    lines.extend(f"  - {note}" for note in commit.notes if note)
    return lines


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``."""
    groups: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        groups[_section(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for section in SECTIONS:
        commits = sorted(groups[section], key=lambda c: (c.scope is not None, c.scope or "", c.subject))
        if not commits:
            continue
        lines.extend(["", f"### {section}", ""])
        for commit in commits:
            lines.extend(_entry(commit))
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
