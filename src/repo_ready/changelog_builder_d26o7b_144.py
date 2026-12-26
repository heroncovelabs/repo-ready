"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers and
  subject).  Messages that do not follow the convention are still returned,
  with ``conventional=False`` and ``type=None``.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list, including the pre-1.0 (``0.x``) rules:
  a breaking change bumps the minor version and a feature bumps the patch
  version.
- :func:`build_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, bug fixes, other changes.

Everything is pure and deterministic: the output depends only on the inputs
(no clock, no randomness), and entries are sorted so the input order of the
commits does not change the rendered notes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "build_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<description>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]?| #)(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z-]*(?::[ \t]| #)|^BREAKING[ -]CHANGE(?::| #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    raw: str
    subject: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    description: str = ""
    breaking: bool = False
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)
    body: str = ""


def _drop_trailing_footer_block(lines: list[str]) -> list[str]:
    """Remove a final blank-separated paragraph that starts with a footer token."""
    stripped = list(lines)
    while stripped and stripped[-1] == "":
        stripped.pop()
    start = len(stripped)
    while start > 0 and stripped[start - 1] != "":
        start -= 1
    if start < len(stripped) and _FOOTER_TOKEN_RE.match(stripped[start]):
        return stripped[:start]
    return stripped


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    ``breaking`` is true when the header has a ``!`` before the colon or when
    the message has a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  A
    footer continues on following lines until a blank line or another footer
    token.  Non-conventional messages keep their first line as ``subject``
    and ``description``; they are never treated as conventional, but a
    breaking footer in them is still honoured.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = [line.rstrip() for line in text.split("\n")]
    subject = lines[0].strip() if lines else ""

    match = _HEADER_RE.match(subject)
    rest = lines[1:]

    footers: list[list[str]] = []
    body_lines: list[str] = []
    current: list[str] | None = None
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer:
            current = [footer.group("text").strip()]
            footers.append(current)
            continue
        if current is not None and line != "" and not _FOOTER_TOKEN_RE.match(line):
            current.append(line.strip())
            continue
        current = None
        body_lines.append(line)

    notes = tuple(" ".join(part for part in footer if part) for footer in footers)
    body_lines = _drop_trailing_footer_block(body_lines)
    body = "\n".join(body_lines).strip("\n")
    footer_breaking = bool(notes)

    if match:
        return ConventionalCommit(
            raw=message,
            subject=subject,
            conventional=True,
            type=match.group("type").lower(),
            scope=match.group("scope"),
            description=match.group("description").strip(),
            breaking=bool(match.group("bang")) or footer_breaking,
            breaking_notes=notes,
            body=body,
        )
    return ConventionalCommit(
        raw=message,
        subject=subject,
        conventional=False,
        type=None,
        scope=None,
        description=subject,
        breaking=footer_breaking,
        breaking_notes=notes,
        body=body,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no commits).

    Any breaking commit requires ``major``; a ``feat`` requires ``minor``;
    any other commit requires ``patch``.
    """
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        else:
            candidate = "patch"
        if level is None or _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Compute the next version from ``base`` and a list of commits.

    ``commits`` may hold :class:`ConventionalCommit` objects or raw messages.
    With no commits the base version is returned unchanged.

    Pre-1.0 rules (``base`` major is 0): a breaking change bumps the minor
    version and resets patch (``0.2.3`` -> ``0.3.0``); a feature or any other
    change bumps the patch version (``0.2.3`` -> ``0.2.4``).  Nothing in
    pre-1.0 bumps the major version.  From 1.0.0 on the standard rules apply:
    breaking -> major, feature -> minor, other -> patch.
    """
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]
    bump = determine_bump(parsed)
    major, minor, patch = parse_version(base)
    if bump is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if bump == "major":
            return f"0.{minor + 1}.0"
        # Pre-1.0: features and fixes both bump the patch version.
        return f"0.{minor}.{patch + 1}"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.description, commit.raw)


def _format_entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"


def build_release_notes(version: str, commits: Sequence[ConventionalCommit | str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections, in order: ``### Breaking Changes`` (any breaking commit, listed
    once), ``### Features`` (``feat``), ``### Bug Fixes`` (``fix``) and
    ``### Other Changes`` (everything else, including non-conventional
    commits).  Empty sections are omitted.  Entries are sorted by scope and
    description, so the output does not depend on the commit order.  ``date``
    is written verbatim when given; no clock is read.
    """
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]
    version = version.strip()
    heading = f"## [{version}]" + (f" - {date}" if date else "")

    breaking = sorted((c for c in parsed if c.breaking), key=_sort_key)
    features = sorted((c for c in parsed if not c.breaking and c.type == "feat"), key=_sort_key)
    fixes = sorted((c for c in parsed if not c.breaking and c.type == "fix"), key=_sort_key)
    other = sorted((c for c in parsed if not c.breaking and c.type not in ("feat", "fix")), key=_sort_key)

    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ]
    lines = [heading, ""]
    for title, items in sections:
        if not items:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_format_entry(c) for c in items)
        lines.append("")
    if len(lines) == 2:
        lines.append("No notable changes.")
        lines.append("")
    return "\n".join(lines)
