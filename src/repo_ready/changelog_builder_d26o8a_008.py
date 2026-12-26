"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject, body and footers.  A commit is breaking when its
header carries ``!`` before the colon or when a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer is present.  Messages whose header does not
follow the convention are still returned, flagged as non-conventional.

``compute_bump`` and ``next_version`` derive the next semantic version from a
base version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` bumps the minor version;
- a ``fix`` bumps the patch version;
- anything else (other types, non-conventional commits) does not bump.

While the major version is ``0`` the public API is not considered stable, so
every bump is shifted down one level: breaking changes bump the minor
version and features bump the patch version (fixes still bump the patch).

``render_release_notes`` produces Markdown with entries grouped, in order,
under *Breaking Changes*, *Features*, *Bug Fixes* and *Other Changes*.  Each
commit appears in exactly one group and entries are sorted by scope and
subject, so the same set of commits always renders identically.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "compute_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_BUMP_RANK = {MAJOR: 3, MINOR: 2, PATCH: 1}

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the raw first line.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or the subject when only ``!`` marks
    the commit as breaking.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header)

    body, footers = _split_body_and_footers(lines[1:])
    breaking_notes = [value for token, value in footers if token in _BREAKING_TOKENS]
    subject = match["subject"].strip()
    bang = match["bang"] is not None
    breaking = bang or bool(breaking_notes)
    if breaking_notes:
        breaking_note: str | None = breaking_notes[0]
    elif bang:
        breaking_note = subject
    else:
        breaking_note = None

    scope = match["scope"].strip() if match["scope"] else None
    return ConventionalCommit(
        subject=subject,
        type=match["type"].lower(),
        scope=scope,
        breaking=breaking,
        breaking_note=breaking_note,
        body=body,
        footers=footers,
    )


def _split_body_and_footers(
    lines: list[str],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Separate the body from the trailing footer paragraph, if any."""
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line.rstrip())
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    footers: list[tuple[str, str]] = []
    if paragraphs and _FOOTER_RE.match(paragraphs[-1][0]):
        for line in paragraphs.pop():
            match = _FOOTER_RE.match(line)
            if match:
                footers.append((match["token"], match["value"].strip()))
            else:
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}".strip())

    body = "\n\n".join("\n".join(paragraph) for paragraph in paragraphs)
    return body, tuple(footers)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r} (expected MAJOR.MINOR.PATCH)")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def compute_bump(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    major, _, _ = _parse_version(base_version)
    bump: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            level = MINOR if major == 0 else MAJOR
        elif commit.type == "feat":
            level = PATCH if major == 0 else MINOR
        elif commit.type == "fix":
            level = PATCH
        else:
            continue
        if bump is None or _BUMP_RANK[level] > _BUMP_RANK[bump]:
            bump = level
    return bump


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    The base version is returned unchanged when no commit warrants a bump.
    """
    major, minor, patch = _parse_version(base_version)
    bump = compute_bump(base_version, commits)
    if bump == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif bump == MINOR:
        minor, patch = minor + 1, 0
    elif bump == PATCH:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "other" and commit.conventional:
        label = commit.type if commit.scope is None else f"{commit.type}({commit.scope})"
    else:
        label = commit.scope
    text = commit.subject
    if section == "breaking" and commit.breaking_note not in (None, commit.subject):
        note = " ".join(commit.breaking_note.split())
        text = f"{text} — {note}"
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    release_date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section_of(commit)].append(commit)

    heading = f"## {version}" if release_date is None else f"## {version} ({release_date})"
    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key], key=lambda c: (c.scope or "", c.subject, c.type or ""))
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [_entry(commit, key) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No notable changes._"]
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    release_date: str | None = None,
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return Release(
        version=version,
        bump=compute_bump(base_version, parsed),
        notes=render_release_notes(version, parsed, release_date),
    )
