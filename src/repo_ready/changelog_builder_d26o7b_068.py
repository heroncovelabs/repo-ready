"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a `Conventional Commits
<https://www.conventionalcommits.org/>`_ message into its type, optional
scope, subject and breaking-change markers (a ``!`` before the colon and/or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do not
follow the convention are still accepted and flagged ``conventional=False``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, a ``feat`` bumps minor and
  a ``fix`` bumps patch;
- before ``1.0.0`` (``0.y.z``) the public API is not stable, so a breaking
  change bumps minor and a ``feat`` or ``fix`` bumps patch; a breaking change
  never promotes a ``0.y.z`` version to ``1.0.0``;
- commits of any other type (or non-conventional commits) do not trigger a
  release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Each commit appears exactly once and entries keep their input order, so the
same input always renders the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_TITLES = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For a non-conventional message ``type`` and ``scope`` are ``None``,
    ``conventional`` is ``False`` and ``subject`` is the first line.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header, body = lines[0].strip(), lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None, scope=None, subject=header, conventional=False
        )

    description = _breaking_footer(body)
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text ("" if empty), else ``None``.

    The footer value continues over following lines until the next footer
    token; continuation lines are joined with single spaces.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is
    accepted and dropped); otherwise ``ValueError`` is raised.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (
        int(match.group(name)) for name in ("major", "minor", "patch")
    )

    parsed = _coerce(commits)
    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    fix = any(commit.type == "fix" for commit in parsed)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_index(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return 0
    if commit.type == "feat":
        return 1
    if commit.type == "fix":
        return 2
    return 3


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking_description:
        text = f"{text} — {commit.breaking_description}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## <version>`` or ``## <version> (<date>)``.  When there
    are no commits the body reads ``No notable changes.``
    """
    sections: list[list[str]] = [[] for _ in _SECTION_TITLES]
    for commit in _coerce(commits):
        sections[_section_index(commit)].append(_entry(commit))

    heading = f"## {version}" if date is None else f"## {version} ({date})"
    blocks = [heading]
    for title, entries in zip(_SECTION_TITLES, sections):
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"
