"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are kept as non-conventional commits so
they still show up in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version (the minor version while the
  base is ``0.x``, since pre-1.0 releases make no stability promise);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

``render_release_notes`` produces grouped Markdown with sections ordered as
breaking changes, features, fixes and other changes.  Entries keep the
order of the input commits and empty sections are omitted, so the same input
always yields byte-identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the text of a ``BREAKING CHANGE`` footer when one is present.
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
    """Parse a commit message into a :class:`Commit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("breaking") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value runs until the next footer token or the end of the
    message; its lines are joined with single spaces.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the highest bump (``major``/``minor``/``patch``) the commits need."""
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type in _FEATURE_TYPES:
            candidate = "minor"
        elif commit.type in _FIX_TYPES:
            candidate = "patch"
        else:
            continue
        if level is None or _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.  While ``MAJOR`` is ``0`` a breaking
    change bumps the minor version instead of the major version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using the
    footer text when present.  Non-conventional commits and conventional
    types other than features and fixes go under "Other Changes".
    """
    sections: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        if commit.breaking:
            sections["Breaking Changes"].append(
                _entry(commit.scope, commit.breaking_note or commit.subject)
            )
        elif commit.type in _FEATURE_TYPES:
            sections["Features"].append(_entry(commit.scope, commit.subject))
        elif commit.type in _FIX_TYPES:
            sections["Bug Fixes"].append(_entry(commit.scope, commit.subject))
        elif commit.type is not None:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            sections["Other Changes"].append(_entry(label, commit.subject))
        else:
            sections["Other Changes"].append(_entry(None, commit.subject))

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for title, entries in sections.items():
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"


def _entry(label: str | None, text: str) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"
