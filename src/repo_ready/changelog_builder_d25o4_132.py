"""Parse Conventional Commits and build the next SemVer release from them.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  A
  header of the form ``type(scope)!: subject`` is conventional; the scope and
  ``!`` are optional.  A ``BREAKING CHANGE: note`` (or ``BREAKING-CHANGE:``)
  footer line also marks the commit as breaking; following non-blank lines
  continue the note.  Any other message is kept as a non-conventional commit
  whose subject is its first line.
- :func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version: breaking
  changes bump major, ``feat`` bumps minor, ``fix`` and ``perf`` bump patch and
  everything else leaves the version unchanged.  Before 1.0.0 the public API
  is not stable, so a breaking change bumps minor instead of major.
- :func:`render_release_notes` renders Markdown release notes grouped into
  :data:`SECTIONS`, in that order.  Empty sections are omitted and entries
  are sorted by scope then subject, so the output never depends on the order
  of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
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
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*\S)\s*$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lowercased and is ``None`` for a non-conventional commit.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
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
    """Parse ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    scope = match["scope"].strip() if match["scope"] is not None else None
    if scope == "":
        return Commit(type=None, scope=None, subject=header)
    note = _breaking_note(lines[1:])
    return Commit(
        type=match["type"].lower(),
        scope=scope,
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer note in ``body``, if any."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line.strip())
        if match is None:
            continue
        parts = [match["note"]]
        for continuation in body[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version that follows ``base`` after releasing ``commits``."""
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    commits = list(commits)
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type in _PATCH_TYPES for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.breaking_note or "")


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.breaking_note is not None:
        text = f"{text}: {commit.breaking_note}"
    if commit.scope is not None:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)
    lines = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=_sort_key)
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [_entry(commit) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
