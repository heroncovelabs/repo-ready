"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (either the ``!``
marker in the header or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages whose header does not follow the convention are still
returned, flagged as non-conventional, so no commit is silently lost.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` onwards a breaking change bumps MAJOR, a ``feat`` bumps
  MINOR and a ``fix`` or ``perf`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not considered stable, so a
  breaking change bumps MINOR instead of MAJOR, ``feat`` also bumps MINOR and
  ``fix``/``perf`` bump PATCH;
- if no commit warrants a release the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order).  Entries inside each
group are sorted by scope and subject, so the output depends only on the set
of commits, not on the order they were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A commit message split into its Conventional Commits parts.

    For a non-conventional message ``type`` and ``scope`` are ``None``,
    ``conventional`` is ``False`` and ``subject`` is the first line.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if
    any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message into a :class:`ParsedCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    breaking_description = _breaking_footer(lines[1:])

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
            conventional=False,
        )

    scope = (match.group("scope") or "").strip() or None
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the text of a ``BREAKING CHANGE`` footer, or ``None``.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            continuation = continuation.strip()
            if not continuation or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation)
        return " ".join(part for part in parts if part)
    return None


def _as_parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is
    accepted and dropped).  Raises :class:`ValueError` otherwise.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _as_parsed(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type in _PATCH_TYPES for c in parsed)

    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type in _PATCH_TYPES:
        return "fix"
    return "other"


def _entry(commit: ParsedCommit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = f"{commit.subject} ({commit.breaking_description})"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ParsedCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; ``date`` (e.g. ``2026-01-02``) is appended to
    the heading when given.  The result always ends with a newline.
    """
    grouped: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_parsed(commits):
        grouped[_section_for(commit)].append(commit)

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(
            grouped[key],
            key=lambda c: (c.scope or "", c.subject, c.breaking_description or ""),
        )
        if not entries:
            continue
        lines.extend(["", f"### {title}", ""])
        lines.extend(_entry(commit, key) for commit in entries)
    if len(lines) == 1:
        lines.extend(["", "No notable changes."])
    return "\n".join(lines) + "\n"
