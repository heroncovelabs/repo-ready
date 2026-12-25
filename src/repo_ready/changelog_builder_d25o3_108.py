"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  A
  header of the form ``type(scope)!: subject`` is conventional; the scope and
  ``!`` are optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer
  also marks the commit as breaking and its text becomes ``breaking_note``.
  Any other message is kept as a non-conventional commit whose subject is the
  first line.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list.  From 1.0.0 on, breaking changes bump major,
  ``feat`` bumps minor and ``fix``/``perf`` bump patch.  Before 1.0.0 every
  bump shifts down one level: breaking changes bump minor and features bump
  patch.  Without a releasable commit the base version is returned unchanged.
- :func:`render_release_notes` renders Markdown grouped into
  :data:`SECTIONS`, in that order.  Each commit appears in exactly one section
  (breaking commits only under "Breaking Changes"), entries are sorted within
  a section and empty sections are omitted, so the output does not depend on
  the order of the input commits.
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

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]*\S[^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits; ``type``
    is lower-cased.  ``breaking_note`` is the ``BREAKING CHANGE`` footer text,
    or ``None`` when the commit has no such footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_note(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from the lines after the header."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [commit if isinstance(commit, Commit) else parse_commit(commit) for commit in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the SemVer 1.0.0+ level; :func:`next_version` applies the 0.x rules.
    """
    level = None
    for commit in _coerce(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            return "major"
        if commit.type in _MINOR_TYPES:
            level = "minor"
        elif commit.type in _PATCH_TYPES and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version after ``base`` (``X.Y.Z``, optional ``v``) given ``commits``."""
    match = _VERSION_RE.match(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"base version must look like MAJOR.MINOR.PATCH, got {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type in _MINOR_TYPES:
        return "Features"
    if commit.type in _PATCH_TYPES:
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit, section: str) -> tuple[str, str]:
    """Return ``(label, text)`` for one release-note bullet."""
    if section == "Other Changes" and commit.conventional:
        label = commit.type if commit.scope is None else f"{commit.type}({commit.scope})"
    else:
        label = commit.scope or ""
    text = commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{text} ({commit.breaking_note})"
    return label, text


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    grouped: dict[str, list[tuple[str, str]]] = {section: [] for section in SECTIONS}
    for commit in _coerce(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    lines = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [f"- **{label}:** {text}" if label else f"- {text}" for label, text in entries]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
