"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` splits a commit message into type, optional scope,
  breaking ``!`` marker, ``BREAKING CHANGE`` footer(s) and subject.
  Messages that do not follow the Conventional Commits header format are
  returned with ``conventional=False`` and type ``None``.
- :func:`compute_bump` and :func:`next_version` derive the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` version and a commit list,
  including the pre-1.0 (``0.x``) rules: a breaking change bumps the minor
  version and a feature bumps the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.

Everything is pure and deterministic: the same inputs always produce the
same output, and entries keep the order in which the commits were given.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "compute_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": ?(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?::[ \t]?| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_BREAKING = "BREAKING CHANGES"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased type / verbatim scope.  ``subject``
    is the description from the header.  ``breaking`` is true when the header
    has a ``!`` marker or a ``BREAKING CHANGE`` footer exists.
    ``breaking_notes`` holds the values of the ``BREAKING CHANGE`` footers.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    footers: tuple[tuple[str, str], ...] = field(default=())
    body: str = ""


def _split_footer(rest: list[str]) -> tuple[list[str], list[str]]:
    """Split message lines after the header into (body, footer) lines.

    The footer is the final blank-line separated paragraph, provided its first
    line is a footer (``Token: value`` or ``Token #value``).  Indented lines
    continue the preceding footer.
    """
    end = len(rest)
    while end > 0 and rest[end - 1].strip() == "":
        end -= 1
    start = end
    while start > 0 and rest[start - 1].strip() != "":
        start -= 1
    paragraph = rest[start:end]
    if not paragraph or not _FOOTER_RE.match(paragraph[0]):
        return rest[:end], []
    if any(not (_FOOTER_RE.match(l) or l[:1] in (" ", "\t")) for l in paragraph):
        return rest[:end], []
    return rest[:start], paragraph


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message.

    Non-conventional messages yield ``conventional=False``, ``type=None``,
    ``breaking=False`` and the first line as ``subject``.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(raw=message, conventional=False, subject=header,
                            body="\n".join(lines[1:]).strip("\n"))

    body_lines, footer_lines = _split_footer(lines[1:])
    footers: list[tuple[str, str]] = []
    for line in footer_lines:
        fm = _FOOTER_RE.match(line)
        if fm:
            footers.append((fm.group("token"), fm.group("value").strip()))
        else:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
    breaking_notes = [value for token, value in footers if token in _BREAKING_TOKENS]

    commit_type = match.group("type").lower()
    scope = match.group("scope")
    bang = match.group("bang") is not None
    body = "\n".join(body_lines).strip("\n")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=commit_type,
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bang or bool(breaking_notes),
        breaking_notes=tuple(breaking_notes),
        footers=tuple(footers),
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def compute_bump(commits: Iterable[ParsedCommit], base_major: int = 1) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    Breaking changes give ``major``; features give ``minor``; fixes and
    performance improvements give ``patch``.  Other commits do not release.
    Pass the base major version as *base_major* so that pre-1.0 releases use
    the ``0.x`` rules: breaking changes bump ``minor`` and features bump
    ``patch``.
    """
    has_breaking = False
    has_feat = False
    has_fix = False
    for commit in commits:
        if commit.breaking:
            has_breaking = True
        elif commit.type == "feat":
            has_feat = True
        elif commit.type in ("fix", "perf"):
            has_fix = True
    if has_breaking:
        return "minor" if base_major == 0 else "major"
    if has_feat:
        return "patch" if base_major == 0 else "minor"
    if has_fix:
        return "patch"
    return None


def next_version(base: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version after *base* given *commits*.

    Returns *base* (normalized to ``MAJOR.MINOR.PATCH``) when no commit
    requires a release.
    """
    major, minor, patch = parse_version(base)
    bump = compute_bump(commits, base_major=major)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking and commit.breaking_notes:
        notes = "; ".join(" ".join(n.split()) for n in commit.breaking_notes if n)
        if notes:
            text = f"{text} (BREAKING: {notes})"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for *version* from parsed *commits*.

    Sections appear in the order breaking changes, features, bug fixes, other
    changes; empty sections are omitted.  A commit appears once: breaking
    commits go to the breaking section regardless of type, and non-conventional
    commits go to other changes.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            breaking.append(_entry(commit))
        elif commit.type == "feat":
            features.append(_entry(commit))
        elif commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit))

    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for title, entries in (
        (_SECTION_BREAKING, breaking),
        (_SECTION_FEATURES, features),
        (_SECTION_FIXES, fixes),
        (_SECTION_OTHER, other),
    ):
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
