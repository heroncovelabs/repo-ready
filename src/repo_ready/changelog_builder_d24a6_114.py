"""Conventional Commits parser with a deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, subject, body and any ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next release from a base version:

- ``>=1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0, where the public API is not yet stable): every level
  shifts down one, so breaking -> minor and ``feat``/``fix`` -> patch.

Any other commit (including non-conventional ones) does not trigger a
release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown with sections in a fixed order:
Breaking Changes, Features, Bug Fixes, Other Changes.  Empty sections are
omitted and entries within a section are sorted by scope then subject, so the
output does not depend on the order commits were supplied in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")

_LEVELS = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message``; raise :class:`ValueError` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    rest = lines[1:]
    breaking_description = _breaking_footer(rest)
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
            body=body,
            conventional=False,
        )
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    Footers only appear after a blank line separating them from the header.
    Continuation lines are joined until the next footer token or the end.
    """
    collected: list[str] | None = None
    seen_blank = False
    for line in lines:
        stripped = line.strip()
        if collected is not None:
            if _FOOTER_TOKEN_RE.match(stripped):
                break
            if stripped:
                collected.append(stripped)
            continue
        if not stripped:
            seen_blank = True
            continue
        match = _BREAKING_FOOTER_RE.match(stripped)
        if seen_blank and match:
            text = match.group("text").strip()
            collected = [text] if text else []
    if collected is None:
        return None
    return " ".join(collected)


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the stable (``>=1.0.0``) level; ``next_version`` applies the
    pre-1.0 shift.
    """
    level = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, 1)
        elif commit.type == "fix":
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level is not None and major == 0:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, described by
    their footer text when present and by their subject otherwise.
    """
    grouped: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section_of(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    out = [heading]
    for key, title in _SECTIONS:
        # The rendered entry breaks ties so equal scope/subject pairs never
        # fall back to input order.
        entries = [
            entry
            for _, _, entry in sorted(
                (c.scope or "", c.subject, _entry(c, key)) for c in grouped[key]
            )
        ]
        if entries:
            out += ["", f"### {title}", "", *entries]
    return "\n".join(out) + "\n"
