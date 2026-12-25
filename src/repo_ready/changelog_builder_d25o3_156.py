"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header does not follow the
``type(scope)!: subject`` grammar are kept as non-conventional commits so no
change is silently dropped.  :func:`next_version` derives the next SemVer
version from a base version and a commit list, and
:func:`render_release_notes` renders grouped Markdown notes.

Bump rules:

- ``>=1.0.0``: a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch.
- ``0.x`` (pre-1.0): the public API is unstable, so everything shifts down one
  level: a breaking change bumps minor and ``feat`` or ``fix`` bump patch.
- Any other commit (``docs``, ``chore``, non-conventional, ...) releases
  nothing on its own; with no releasable commit the base version is returned.

Release notes are deterministic: sections always appear in :data:`SECTIONS`
order, empty sections are omitted and entries within a section are sorted by
scope and text, so the input order of commits does not matter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVELS: tuple[str, ...] = (MAJOR, MINOR, PATCH)

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``conventional`` is ``False`` when the header does not follow the
    Conventional Commits grammar; ``type`` and ``scope`` are then empty,
    ``subject`` is the first line of the message and the commit is never
    breaking.  ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, or
    the subject when the breakage is only marked with ``!``.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a full commit message (header, optional body and footers)."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )

    subject = match.group("subject").strip()
    scope = match.group("scope")
    note = _breaking_footer(lines[1:])
    if note is None and match.group("bang"):
        note = subject
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=subject,
        breaking=note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return the semantic bump the commits call for, ignoring 0.x rules."""
    levels = set()
    for commit in commits:
        if commit.breaking:
            levels.add(MAJOR)
        elif commit.type == "feat":
            levels.add(MINOR)
        elif commit.type == "fix":
            levels.add(PATCH)
    return next((level for level in _LEVELS if level in levels), None)


def next_version(base_version: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the version following ``base_version`` (``X.Y.Z``, optional ``v``).

    ``commits`` may mix parsed commits and raw messages.  Raises
    :class:`ValueError` for a base version that is not plain ``X.Y.Z``.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(_parsed(commits))
    if major == 0 and level is not None:
        level = _LEVELS[min(_LEVELS.index(level) + 1, len(_LEVELS) - 1)]

    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Render Markdown release notes for ``version``, grouped by section.

    A breaking commit is listed once, under Breaking Changes, with its
    breaking note.  ``commits`` may mix parsed commits and raw messages.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {section: [] for section in SECTIONS}
    for commit in _parsed(commits):
        section, text = _section_and_text(commit)
        scope = commit.scope or ""
        prefix = f"**{scope}:** " if scope else ""
        grouped[section].append((scope, text, f"- {prefix}{text}"))

    out = [f"## {version}"]
    for section in SECTIONS:
        entries = sorted(grouped[section])
        if entries:
            out += ["", f"### {section}", ""]
            out += [line for _, _, line in entries]
    if len(out) == 1:
        out += ["", "_No changes._"]
    return "\n".join(out) + "\n"


def _section_and_text(commit: ConventionalCommit) -> tuple[str, str]:
    if commit.breaking:
        return "Breaking Changes", commit.breaking_note or commit.subject
    if commit.type == "feat":
        return "Features", commit.subject
    if commit.type == "fix":
        return "Bug Fixes", commit.subject
    if commit.conventional:
        return "Other Changes", f"{commit.type}: {commit.subject}"
    return "Other Changes", commit.subject


def _parsed(commits: Iterable[ConventionalCommit | str]) -> list[ConventionalCommit]:
    return [commit if isinstance(commit, ConventionalCommit) else parse_commit(commit) for commit in commits]
