"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers,
  subject). Messages that do not follow the Conventional Commits header
  grammar are kept with ``conventional=False`` and never bump the version.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` and a commit list.  Breaking
  changes bump MAJOR, features bump MINOR and fixes bump PATCH.  Pre-1.0
  (``0.x``) rules apply while MAJOR is 0: breaking changes bump MINOR and
  features/fixes bump PATCH, so the MAJOR version is never raised implicitly.
- :func:`render_release_notes` renders Markdown grouped as Breaking Changes,
  Features, Fixes and Other Changes.  Output depends only on its inputs, so
  identical inputs always produce byte-identical notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ParsedCommit",
    "Release",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?::[ \t]?|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}
_SECTIONS: Tuple[Tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """Structured view of a single commit message."""

    raw_subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    description: str = ""
    breaking: bool = False
    breaking_notes: Tuple[str, ...] = ()
    body: str = ""
    footers: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    base_version: str
    version: str
    bump: Optional[str]
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits 1.0 grammar."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = [line.rstrip() for line in message.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    if not lines:
        return ParsedCommit(raw_subject="", conventional=False)
    subject = lines[0]
    match = _HEADER_RE.match(subject)
    if match is None:
        body = "\n".join(lines[1:]).strip()
        return ParsedCommit(raw_subject=subject, conventional=False, body=body)

    rest = lines[1:]
    while rest and not rest[0]:
        rest.pop(0)
    while rest and not rest[-1]:
        rest.pop()

    # Split into blank-line separated paragraphs; the last paragraph is a
    # footer block when its first line is a footer token.
    paragraphs: List[List[str]] = []
    current: List[str] = []
    for line in rest:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    footers: List[Tuple[str, str]] = []
    if paragraphs and _FOOTER_RE.match(paragraphs[-1][0]):
        footers = _parse_footers(paragraphs[-1])
        paragraphs = paragraphs[:-1]
    body = "\n\n".join("\n".join(p) for p in paragraphs)

    breaking_notes = tuple(value for token, value in footers if token in _BREAKING_TOKENS)
    scope = match.group("scope")
    return ParsedCommit(
        raw_subject=subject,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope if scope else None,
        description=match.group("description").strip(),
        breaking=bool(match.group("bang")) or bool(breaking_notes),
        breaking_notes=breaking_notes,
        body=body,
        footers=tuple(footers),
    )


def _parse_footers(lines: Sequence[str]) -> List[Tuple[str, str]]:
    footers: List[Tuple[str, str]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match:
            token = match.group("token")
            if token == "BREAKING-CHANGE":
                token = "BREAKING CHANGE"
            footers.append((token, match.group("value").strip()))
        elif footers:
            # Continuation of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        else:
            return []
    return footers


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip() if isinstance(version, str) else "")
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: Iterable[ParsedCommit], base_version: str = "0.0.0") -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    The bump is the strongest level implied by any commit. Under pre-1.0
    rules (MAJOR == 0) breaking changes map to ``"minor"`` and features and
    fixes map to ``"patch"``.
    """
    pre_1_0 = parse_version(base_version)[0] == 0
    strongest: Optional[str] = None
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            level = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            level = "patch" if pre_1_0 else "minor"
        elif commit.type == "fix":
            level = "patch"
        else:
            continue
        if strongest is None or _BUMP_ORDER[level] > _BUMP_ORDER[strongest]:
            strongest = level
    return strongest


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version; unchanged when no commit warrants a release."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(commits, base_version)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    text = commit.description if commit.conventional else commit.raw_subject
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _section_of(commit: ParsedCommit) -> str:
    if commit.conventional and commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render deterministic Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted. Entries keep input order.
    """
    parse_version(version)
    buckets = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        buckets[_section_of(commit)].append(commit)

    heading = f"## [{version.lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading]
    for key, title in _SECTIONS:
        items = buckets[key]
        if not items:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        for commit in items:
            lines.append(_entry(commit))
            if key == "breaking":
                for note in commit.breaking_notes:
                    lines.append(f"  - BREAKING CHANGE: {' '.join(note.split())}")
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str,
    messages: Iterable[str],
    date: Optional[str] = None,
) -> Release:
    """Parse ``messages``, compute the next version and render its notes."""
    commits = [parse_commit(message) for message in messages]
    bump = determine_bump(commits, base_version)
    version = next_version(base_version, commits)
    notes = render_release_notes(version, commits, date=date)
    return Release(base_version=base_version, version=version, bump=bump, notes=notes)
