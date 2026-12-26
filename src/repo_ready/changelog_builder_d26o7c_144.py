"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, subject and breaking-change marker (a ``!`` before the colon or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do not
follow the convention are still returned, flagged as non-conventional, so
they can be listed under "Other Changes".

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- breaking changes bump the major version (the minor version while ``0.x``);
- ``feat`` commits bump the minor version;
- ``fix`` and ``perf`` commits bump the patch version;
- anything else leaves the version unchanged.

``render_release_notes`` produces grouped Markdown with sections in a fixed
order (Breaking Changes, Features, Bug Fixes, Other Changes).  Each commit
appears in exactly one section and keeps its input order, so the same input
always renders the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\(\s*(?P<scope>[^()\s][^()]*?)\s*\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``conventional`` is ``False`` when the header does not follow the
    convention; ``type`` is then empty and ``subject`` holds the first line.
    ``breaking_description`` is the ``BREAKING CHANGE`` footer text, or the
    subject when the commit is only marked breaking with ``!``.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is the change level from :func:`determine_bump`; for ``0.x``
    bases a ``"major"`` level is applied as a minor version bump.
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    subject = match.group("subject")
    footer = _breaking_footer(lines[1:])
    breaking = bool(match.group("bang")) or footer is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=subject,
        breaking=breaking,
        breaking_description=(footer or subject) if breaking else None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text (with continuation lines)."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation) or _BREAKING_FOOTER_RE.match(
                continuation
            ):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def determine_bump(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the strongest change level (``"major"``/``"minor"``/``"patch"``).

    Returns ``None`` when no commit warrants a release.
    """
    bump = None
    for commit in _as_commits(commits):
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            bump = MINOR
        elif commit.type in _PATCH_TYPES and bump is None:
            bump = PATCH
    return bump


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Compute the next version after ``base`` for ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which is
    dropped from the result.  While the major version is ``0`` a breaking
    change bumps only the minor version, as SemVer treats ``0.x`` as unstable.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    bump = determine_bump(commits)
    if bump == MAJOR and major == 0:
        bump = MINOR
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "Breaking Changes" and commit.breaking_description:
        text = commit.breaking_description
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {section: [] for section in _SECTIONS}
    for commit in _as_commits(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for section in _SECTIONS:
        if grouped[section]:
            lines += ["", f"### {section}", "", *grouped[section]]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(
    base: str,
    messages: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> Release:
    """Compute the next version and its release notes in one step."""
    commits = _as_commits(messages)
    version = next_version(base, commits)
    return Release(
        version=version,
        bump=determine_bump(commits),
        notes=render_release_notes(version, commits, date),
    )
