"""Conventional Commits parsing with deterministic SemVer and changelog output.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, the subject and ``BREAKING CHANGE`` footers.
  Messages that do not follow the convention are returned with
  ``conventional=False`` instead of being rejected.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` and a commit list.  While the
  major version is ``0`` (pre-1.0), breaking changes and features bump the
  minor version and fixes bump the patch version.
- :func:`render_release_notes` groups commits into Markdown sections in the
  fixed order: breaking changes, features, fixes, other changes.

All functions are pure and deterministic: the same inputs always produce the
same output, and commit order within a section is preserved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]*|[ \t]+#)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

SECTION_BREAKING = "Breaking Changes"
SECTION_FEATURES = "Features"
SECTION_FIXES = "Bug Fixes"
SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (SECTION_BREAKING, SECTION_FEATURES, SECTION_FIXES, SECTION_OTHER)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lowercase-normalized for conventional commits;
    ``scope`` is ``None`` when absent.  ``breaking`` is true when the header has
    ``!`` or a ``BREAKING CHANGE`` footer exists; ``breaking_notes`` holds the
    footer descriptions.  Non-conventional messages have ``type`` ``None`` and
    ``subject`` set to the first line of the message.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    body: str = ""
    breaking: bool = False
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits spec."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, conventional=False, subject=header, body="\n".join(rest).strip("\n"))

    # Footers are the final paragraph (after a blank line) made of
    # "token: value" lines.  Everything before it is the body.
    footer_start = len(rest)
    while footer_start > 0 and rest[footer_start - 1].strip() != "":
        footer_start -= 1
    if footer_start == 0 or rest[footer_start - 1].strip() != "":
        footer_start = len(rest)  # no blank separator before the block
    if not any(_FOOTER_RE.match(line.strip()) for line in rest[footer_start:]):
        footer_start = len(rest)  # last paragraph is plain body text
    footers: list[tuple[str, str]] = []
    breaking_notes: list[str] = []
    for line in rest[footer_start:]:
        footer = _FOOTER_RE.match(line.strip())
        if footer is None:
            continue
        token = footer.group("token").replace(" ", "-").upper()
        value = footer.group("value").strip()
        footers.append((token, value))
        if token == "BREAKING-CHANGE":
            breaking_notes.append(value)
    body = "\n".join(rest[:footer_start]).strip("\n")

    breaking = match.group("breaking") is not None or bool(breaking_notes)
    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_notes=tuple(breaking_notes),
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: Iterable[ParsedCommit | str], base_version: str = "1.0.0") -> Optional[str]:
    """Return the bump level (``"major"``, ``"minor"``, ``"patch"``) or ``None``.

    Strings are parsed with :func:`parse_commit`.  Breaking changes give
    ``major`` when the base major version is at least 1, and ``minor`` while
    pre-1.0.  Features give ``minor``, fixes give ``patch``, and other commits
    do not release anything.
    """
    major, _minor, _patch = parse_version(base_version)
    level: Optional[str] = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        candidate: Optional[str] = None
        if parsed.breaking:
            candidate = "major" if major >= 1 else "minor"
        elif parsed.conventional and parsed.type == "feat":
            candidate = "minor"
        elif parsed.conventional and parsed.type == "fix":
            candidate = "patch"
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next version after applying ``commits`` to ``base_version``.

    When no commit warrants a release the base version is returned unchanged.
    """
    commits = list(commits)
    major, minor, patch = parse_version(base_version)
    level = determine_bump(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return SECTION_BREAKING
    if commit.conventional and commit.type == "feat":
        return SECTION_FEATURES
    if commit.conventional and commit.type == "fix":
        return SECTION_FIXES
    return SECTION_OTHER


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, in the first matching section of breaking
    changes, features, fixes, then other changes.  Empty sections are omitted.
    Entries keep their input order.  The output always ends with a newline.
    """
    parse_version(version)
    groups: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        if parsed.conventional:
            label = f"**{parsed.scope}:** {parsed.subject}" if parsed.scope else parsed.subject
        else:
            label = parsed.subject
        groups[_section_for(parsed)].append(f"- {label}")

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for name in _SECTION_ORDER:
        if groups[name]:
            lines.extend([f"### {name}", ""])
            lines.extend(groups[name])
            lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
