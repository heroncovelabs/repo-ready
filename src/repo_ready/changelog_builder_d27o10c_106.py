"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header does not follow the
``type(scope)!: subject`` grammar are kept with ``conventional=False`` so they
can still be listed under "Other Changes".

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is preserved):

- From ``1.0.0`` on: breaking change -> major, ``feat`` -> minor,
  ``fix``/``perf`` -> patch.
- Before ``1.0.0`` (``0.x``): breaking change -> minor, ``feat``/``fix``/
  ``perf`` -> patch, so the major version never leaves ``0`` implicitly.
- Any other commits do not trigger a release; the base version is returned.

:func:`render_release_notes` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries within a section are sorted,
so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)(?P<value>.*)$")
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
_PATCH_TYPES = ("fix", "perf")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, or the
    subject when the commit is only marked breaking with ``!``.  For
    non-conventional commits ``type`` and ``scope`` are ``None`` and
    ``subject`` is the first line of the message.
    """

    header: str
    type: str | None
    scope: str | None
    subject: str
    body: str
    footers: tuple[tuple[str, str], ...]
    breaking: bool
    breaking_note: str | None
    conventional: bool


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def _split_footers(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    Footers are the last paragraph when its first line is a footer token;
    lines that are not tokens continue the previous footer's value.
    """
    start = len(lines)
    while start > 0 and lines[start - 1].strip():
        start -= 1
    if start == len(lines) or not _FOOTER_RE.match(lines[start]):
        return lines, []

    footers: list[tuple[str, str]] = []
    for line in lines[start:]:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match["token"], match["value"].strip()))
        else:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return lines[:start], footers


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(
            header=header,
            type=None,
            scope=None,
            subject=header,
            body="\n".join(lines[1:]).strip(),
            footers=(),
            breaking=False,
            breaking_note=None,
            conventional=False,
        )

    # The leading blank line lets footers directly after the header count as
    # the footer paragraph.
    body_lines, footers = _split_footers([""] + lines[1:])
    notes = [value for token, value in footers if token in _BREAKING_TOKENS]
    subject = match["subject"].strip()
    breaking = bool(match["bang"]) or bool(notes)
    scope = match["scope"].strip() if match["scope"] else None
    return ConventionalCommit(
        header=header,
        type=match["type"].lower(),
        scope=scope or None,
        subject=subject,
        body="\n".join(body_lines).strip(),
        footers=tuple(footers),
        breaking=breaking,
        breaking_note=(notes[0] or subject) if notes else (subject if breaking else None),
        conventional=True,
    )


def _parse_all(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_kind(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the SemVer-1.0+ bump implied by ``commits``, or ``None``."""
    parsed = _parse_all(commits)
    if any(c.breaking for c in parsed):
        return MAJOR
    if any(c.type == "feat" for c in parsed):
        return MINOR
    if any(c.type in _PATCH_TYPES for c in parsed):
        return PATCH
    return None


def _apply_bump(base_version: str, kind: str | None) -> tuple[str, str | None]:
    match = _VERSION_RE.match(base_version.strip()) if isinstance(base_version, str) else None
    if not match:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))
    if major == 0 and kind is not None:
        kind = MINOR if kind == MAJOR else PATCH
    if kind == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif kind == MINOR:
        minor, patch = minor + 1, 0
    elif kind == PATCH:
        patch += 1
    return f"{match['prefix']}{major}.{minor}.{patch}", kind


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base_version`` for ``commits``."""
    return _apply_bump(base_version, bump_kind(commits))[0]


def _entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def _sorted_entries(items: list[tuple[str | None, str]]) -> list[str]:
    return [_entry(scope, text) for scope, text in sorted(items, key=lambda i: (i[0] or "", i[1]))]


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``commits``.

    Breaking commits are listed only under "Breaking Changes" (with their
    breaking note).  "Other Changes" lists the remaining headers verbatim,
    including non-conventional commits.  Empty sections are omitted.
    """
    breaking: list[tuple[str | None, str]] = []
    features: list[tuple[str | None, str]] = []
    fixes: list[tuple[str | None, str]] = []
    others: list[tuple[str | None, str]] = []
    for commit in _parse_all(commits):
        if commit.breaking:
            breaking.append((commit.scope, commit.breaking_note or commit.subject))
        elif commit.type == "feat":
            features.append((commit.scope, commit.subject))
        elif commit.type == "fix":
            fixes.append((commit.scope, commit.subject))
        elif commit.header:
            others.append((None, commit.header))

    title = f"## {version} ({date})" if date else f"## {version}"
    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", others),
    ]
    parts = [title]
    for heading, items in sections:
        if items:
            parts.append(f"### {heading}\n\n" + "\n".join(_sorted_entries(items)))
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = _parse_all(commits)
    version, kind = _apply_bump(base_version, bump_kind(parsed))
    return Release(version=version, bump=kind, notes=render_release_notes(version, parsed, date))
