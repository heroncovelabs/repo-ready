"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (``!`` after the
type/scope, or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages whose header does not follow the convention are kept as
non-conventional commits so they still show up in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Each commit appears exactly once and entries are sorted by scope and
subject, so the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][\w-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the text of a ``BREAKING CHANGE`` footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    breaking_note = _breaking_footer(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=breaking_note is not None,
            breaking_note=breaking_note,
            conventional=False,
        )

    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    note: list[str] | None = None
    for line in body:
        stripped = line.strip()
        if note is None:
            match = _BREAKING_FOOTER_RE.match(stripped)
            if match:
                note = [match.group("note").strip()]
        elif not stripped or _FOOTER_TOKEN_RE.match(stripped):
            break
        else:
            note.append(stripped)
    if note is None:
        return None
    return " ".join(part for part in note if part)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def bump_level(
    commits: Iterable[str | ConventionalCommit], *, pre_1_0: bool = False
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    With ``pre_1_0`` a breaking change only requires a ``"minor"`` bump.
    """
    rank = -1
    for commit in _coerce(commits):
        if commit.breaking:
            level = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            level = "minor"
        elif commit.type in _PATCH_TYPES:
            level = "patch"
        else:
            continue
        rank = max(rank, _LEVELS.index(level))
    return _LEVELS[rank] if rank >= 0 else None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following *base* (``X.Y.Z``, optional ``v``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits, pre_1_0=major == 0)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.type == "feat":
        return _SECTION_FEATURES
    if commit.type == "fix":
        return _SECTION_FIXES
    return _SECTION_OTHER


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{text} — {commit.breaking_note}"
    if section == _SECTION_OTHER and commit.conventional:
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for *version*."""
    groups: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTION_ORDER}
    for commit in _coerce(commits):
        groups[_section(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    parts = [heading]
    for name in _SECTION_ORDER:
        members = sorted(
            groups[name],
            key=lambda c: (c.scope or "", c.type, c.subject, c.breaking_note or ""),
        )
        if members:
            entries = "\n".join(_entry(commit, name) for commit in members)
            parts.append(f"### {name}\n\n{entries}")
    if len(parts) == 1:
        parts.append("No notable changes.")
    return "\n\n".join(parts) + "\n"
