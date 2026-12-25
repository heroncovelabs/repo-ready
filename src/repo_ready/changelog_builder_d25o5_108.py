"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns a raw commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` is parsed; the scope and ``!`` are optional.
  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks the commit
  as breaking and its text becomes the breaking note.  Messages that do not
  follow the format are kept as non-conventional commits whose subject is the
  first line.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version: breaking changes bump major, ``feat`` bumps minor and ``fix`` or
  ``perf`` bump patch.  Before 1.0.0 a breaking change bumps minor instead of
  major.  Without a releasable commit the base version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  :data:`SECTIONS` order, empty sections are omitted and entries are sorted by
  scope then text, so the same commits always give the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "bump_level",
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

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[\w-]+)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER.match(line)
        if not match:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if not match:
        return Commit(None, None, header, False, None, False)
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
        conventional=True,
    )


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type in _PATCH_TYPES and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the version following ``base`` for ``commits``.

    ``commits`` may mix :class:`Commit` objects and raw messages.  ``base`` must
    be a plain ``MAJOR.MINOR.PATCH`` version, otherwise :class:`ValueError`.
    """
    match = _VERSION.match(base)
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(_as_commits(commits))
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return base


def _as_commits(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type in _PATCH_TYPES:
        return FIXES_SECTION
    return OTHER_SECTION


def _entry_text(commit: Commit, section: str) -> str:
    if section == BREAKING_SECTION:
        return commit.breaking_note or commit.subject
    if section == OTHER_SECTION and commit.conventional:
        return f"{commit.type}: {commit.subject}"
    return commit.subject


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    grouped: dict[str, list[tuple[str, str]]] = {section: [] for section in SECTIONS}
    for commit in _as_commits(commits):
        if not commit.subject:
            continue
        section = _section(commit)
        grouped[section].append((commit.scope or "", _entry_text(commit, section)))

    lines = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        for scope, text in entries:
            prefix = f"**{scope}:** " if scope else ""
            lines.append(f"- {prefix}{text}")
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
