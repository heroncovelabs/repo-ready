"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and are never treated as breaking.
- :func:`determine_bump` / :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a list of commit messages.
  Breaking changes bump MAJOR (MINOR while the major version is 0, since
  ``0.x`` is pre-1.0 and any change may break), ``feat`` bumps MINOR and
  ``fix`` bumps PATCH.  Other commits do not cause a release.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

All functions are pure and deterministic: the same inputs always produce the
same output, and entries keep their input order inside each section.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]+|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, in which
    case ``subject`` is the first line of the message.  ``breaking_description``
    is the ``BREAKING CHANGE`` footer text when present, otherwise the subject of
    a ``!``-marked commit, otherwise ``None``.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False
    breaking_description: Optional[str] = None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message according to the Conventional Commits 1.0.0 spec."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ConventionalCommit(raw=message, conventional=False, subject=header)

    rest = lines[1:]
    # Split the remainder into blank-line separated paragraphs.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in rest:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(current)

    footers: list[tuple[str, str]] = []
    body_paragraphs = paragraphs
    if paragraphs and _FOOTER_RE.match(paragraphs[-1][0]):
        footer_block = paragraphs[-1]
        body_paragraphs = paragraphs[:-1]
        for line in footer_block:
            footer = _FOOTER_RE.match(line)
            if footer is not None:
                footers.append((footer.group("token"), footer.group("value").strip()))
            elif footers:
                # Continuation of a multi-line footer value.
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}".strip())

    breaking_footers = [
        value for token, value in footers if token.replace("-", " ") == "BREAKING CHANGE"
    ]
    is_breaking = bool(match.group("breaking")) or bool(breaking_footers)
    description: Optional[str] = None
    if breaking_footers:
        description = breaking_footers[0]
    elif match.group("breaking"):
        description = match.group("subject").strip()

    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=(match.group("scope").strip() or None) if match.group("scope") else None,
        subject=match.group("subject").strip(),
        body="\n\n".join("\n".join(p) for p in body_paragraphs),
        footers=tuple(footers),
        breaking=is_breaking,
        breaking_description=description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: Iterable[str | ConventionalCommit]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commit list.

    The returned level is independent of the base version; :func:`next_version`
    applies the 0.x rule that turns a breaking change into a minor bump.
    """
    level: Optional[str] = None
    order = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if order[candidate] > order[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``, without a leading ``v``.

    If no commit warrants a release the base version is returned unchanged.
    While the base major version is 0 (pre-1.0), a breaking change bumps the
    minor version instead of the major version and resets the patch version.
    """
    major, minor, patch = parse_version(base)
    level = determine_bump(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if level == "major":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: Optional[_datetime.date | str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted.  A breaking commit is listed only under
    Breaking Changes.  Scoped entries are prefixed with ``**scope:**``.  Non-
    conventional commits are listed under Other Changes using their first line.
    """
    sections: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        prefix = f"**{commit.scope}:** " if commit.scope else ""
        if commit.conventional and commit.breaking:
            text = commit.breaking_description or commit.subject
            sections[_SECTION_BREAKING].append(f"- {prefix}{text}")
        elif commit.conventional and commit.type == "feat":
            sections[_SECTION_FEATURES].append(f"- {prefix}{commit.subject}")
        elif commit.conventional and commit.type == "fix":
            sections[_SECTION_FIXES].append(f"- {prefix}{commit.subject}")
        else:
            sections[_SECTION_OTHER].append(f"- {prefix}{commit.subject}")

    if isinstance(date, _datetime.date):
        date_text = date.isoformat()
    else:
        date_text = date
    heading = f"## {version.strip()}"
    if date_text:
        heading += f" ({date_text})"
    lines = [heading, ""]
    for name in _SECTION_ORDER:
        entries = sections[name]
        if not entries:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
