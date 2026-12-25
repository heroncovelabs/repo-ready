"""Conventional Commits parsing and deterministic SemVer changelog building.

Pure standard library. Main entry points:

- ``parse_commit(message)``: parse one commit message into a ``ParsedCommit``.
  Messages whose header does not follow ``type(scope)!: subject`` are still
  returned, with ``conventional=False`` and ``type=None``.
- ``compute_bump(commits)``: return ``"major"``, ``"minor"``, ``"patch"`` or
  ``None`` for the highest bump implied by the commits.
- ``next_version(base, commits)``: apply the bump to a ``MAJOR.MINOR.PATCH``
  base version (an optional leading ``v`` is accepted). With no releasable
  commits the base version is returned unchanged.
- ``render_release_notes(version, commits, date=None)``: deterministic Markdown
  grouped into Breaking Changes, Features, Bug Fixes and Other Changes.

Bump rules (Conventional Commits + SemVer):

- ``BREAKING CHANGE`` footer or ``!`` after type/scope -> major.
- ``feat`` -> minor.
- ``fix`` -> patch.
- Any other type, or a non-conventional message, does not bump.

Pre-1.0 rules (base major version 0): a major bump is downgraded to minor,
so breaking changes bump MINOR and reset PATCH. Features also bump MINOR, and
fixes bump PATCH, mirroring the common semantic-release behaviour.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "compute_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?", re.MULTILINE)
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")

_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lowercase-normalised type / raw scope; both are
    ``None`` when the message is not conventional. ``subject`` is the header
    subject for conventional commits and the first line otherwise.
    """

    raw: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    conventional: bool = False
    body: str = ""


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message (header, optional body and footers)."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    body = "\n".join(lines[1:]).strip("\n")
    breaking_footer = bool(_BREAKING_FOOTER_RE.search(body))

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            subject=header,
            breaking=breaking_footer,
            conventional=False,
            body=body,
        )

    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope if scope else None,
        breaking=breaking_footer or match.group("bang") is not None,
        conventional=True,
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) or raise ValueError."""
    if not isinstance(version, str):
        raise ValueError(f"invalid version: {version!r}")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _commit_level(commit: ParsedCommit) -> str | None:
    if commit.breaking:
        return "major"
    if commit.conventional and commit.type == "feat":
        return "minor"
    if commit.conventional and commit.type == "fix":
        return "patch"
    return None


def _as_parsed(commits: Iterable[ParsedCommit | str]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def compute_bump(commits: Iterable[ParsedCommit | str], base_major: int | None = None) -> str | None:
    """Return the highest bump level implied by ``commits``, or ``None``.

    When ``base_major`` is 0 (pre-1.0), a ``major`` level is reported as
    ``minor``.
    """
    best: str | None = None
    for commit in _as_parsed(commits):
        level = _commit_level(commit)
        if level is not None and (best is None or _BUMP_ORDER[level] > _BUMP_ORDER[best]):
            best = level
    if best == "major" and base_major == 0:
        return "minor"
    return best


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base`` and ``commits``."""
    major, minor, patch = parse_version(base)
    level = compute_bump(commits, base_major=major)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


_SECTIONS: Sequence[tuple[str, str]] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date: str | None = None,
) -> str:
    """Render deterministic Markdown release notes for ``version``.

    Commits keep their input order inside each section. Empty sections are
    omitted. ``date`` is only included when given, so output stays stable.
    """
    heading = f"## {version}"
    if date:
        heading += f" ({date})"
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_parsed(commits):
        groups[_section_key(commit)].append(_entry(commit))

    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    if all(not entries for entries in groups.values()):
        lines.append("No notable changes.")
        lines.append("")
    return "\n".join(lines)
