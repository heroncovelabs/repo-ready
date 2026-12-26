"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns a commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are kept with
  ``conventional=False`` and are never treated as breaking.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.  While the major
  version is ``0`` the pre-1.0 rules apply: breaking changes bump the minor
  version and features/fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown ordered as breaking
  changes, features, fixes and other changes.  Output depends only on the
  inputs (no dates, no clock, entries sorted inside each group).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_release",
    "ReleaseBuild",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """Structured view of one commit message."""

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    body: str = ""
    footers: tuple = field(default_factory=tuple)
    breaking_description: Optional[str] = None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message following the Conventional Commits 1.0.0 format."""
    text = (message or "").replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body="\n".join(rest).strip("\n"),
        )

    commit_type = match.group("type").lower()
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    subject = match.group("subject")

    # Split the remainder into body and footers.  Footers are the trailing
    # paragraph(s) whose first line looks like ``Token: value`` or ``Token #value``.
    # Continuation lines (not starting a new footer) belong to the previous footer.
    body_lines: list[str] = []
    footers: list[tuple[str, str]] = []
    # A footer starts a paragraph or follows another footer line; other
    # non-blank lines after a footer continue the previous footer's value.
    in_footer = False
    paragraph_start = True
    for line in rest:
        if not line.strip():
            paragraph_start = True
            in_footer = False
            if not footers:
                body_lines.append("")
            continue
        footer = _FOOTER_RE.match(line) if (paragraph_start or in_footer) else None
        if footer:
            token = footer.group("token").replace("-", " ").upper()
            footers.append((token, footer.group("value").strip()))
            in_footer = True
        elif in_footer:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        else:
            body_lines.append(line)
        paragraph_start = False

    body = "\n".join(body_lines).strip("\n")
    breaking_footers = [value for token, value in footers if token == "BREAKING CHANGE"]
    breaking = bool(match.group("bang")) or bool(breaking_footers)
    breaking_description = breaking_footers[0] if breaking_footers else None

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=commit_type,
        scope=scope,
        subject=subject,
        breaking=breaking,
        body=body,
        footers=tuple(footers),
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers."""
    match = _VERSION_RE.match((version or "").strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit], base_version: str) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (nothing releasable).

    Pre-1.0 (major == 0) rules: breaking changes raise the minor component
    (``0.x`` -> ``0.x+1.0``) and features/fixes raise the patch component.
    """
    major, _, _ = parse_version(base_version)
    has_breaking = False
    has_feat = False
    has_fix = False
    for commit in commits:
        if commit.breaking:
            has_breaking = True
        elif commit.conventional and commit.type == "feat":
            has_feat = True
        elif commit.conventional and commit.type == "fix":
            has_fix = True
    if has_breaking:
        return "minor" if major == 0 else "major"
    if has_feat:
        return "patch" if major == 0 else "minor"
    if has_fix:
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version as ``MAJOR.MINOR.PATCH``.

    When no commit warrants a release the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(list(commits), base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _sort_key(commit: ParsedCommit) -> tuple:
    return (commit.scope or "", commit.subject, commit.raw)


def _section_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(version: str, commits: Sequence[ParsedCommit]) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind."""
    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_of(commit)].append(commit)

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        entries = sorted(groups[key], key=_sort_key)
        if not entries:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(c) for c in entries)
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ReleaseBuild:
    """Result of :func:`build_release`."""

    base_version: str
    version: str
    bump: Optional[str]
    notes: str


def build_release(base_version: str, messages: Iterable[str]) -> ReleaseBuild:
    """Parse commit messages, compute the next version and render its notes."""
    commits = [parse_commit(m) for m in messages]
    version = next_version(base_version, commits)
    return ReleaseBuild(
        base_version=base_version,
        version=version,
        bump=bump_level(commits, base_version),
        notes=render_release_notes(version, commits),
    )
