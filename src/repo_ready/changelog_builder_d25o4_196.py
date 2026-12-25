"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change marker (either ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are kept as non-conventional commits so
they still show up in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` bumps the patch version;
- otherwise the base version is returned unchanged.

While the major version is ``0`` (pre-1.0 development) a breaking change
bumps the minor version instead of the major version; ``feat`` and ``fix``
behave as above.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries keep the order of the input commits, so the same input always yields
byte-identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "ConventionalCommit",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the whole first line of the message.
    """

    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    conventional: bool
    header: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            conventional=False,
            header=header,
        )

    footer_text = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer_text is not None,
        breaking_description=footer_text,
        conventional=True,
        header=header,
    )


def _breaking_footer(body_lines: Sequence[str]) -> Optional[str]:
    """Return the text of the first breaking-change footer, if any.

    Continuation lines are joined until a blank line or another footer.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def determine_bump(commits: Iterable[ConventionalCommit]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    bump: Optional[str] = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            bump = "minor"
        elif commit.type == "fix" and bump is None:
            bump = "patch"
    return bump


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after *base_version*.

    A leading ``v`` on *base_version* is accepted and dropped from the result.
    Raises :class:`ValueError` if *base_version* is not a plain SemVer core.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    bump = determine_bump(commits)
    if bump == "major" and major == 0:
        bump = "minor"

    if bump == "major":
        major, minor, patch = major + 1, 0, 0
    elif bump == "minor":
        minor, patch = minor + 1, 0
    elif bump == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "other":
        return f"- {commit.header}"
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under Breaking Changes, using the footer
    description when present.  Commits with an empty header are skipped.
    """
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if not commit.header:
            continue
        section = _section_key(commit)
        grouped[section].append(_entry(commit, section))

    title = f"## {version} ({date})" if date else f"## {version}"
    blocks = [title]
    for key, heading in _SECTIONS:
        if grouped[key]:
            blocks.append(f"### {heading}\n\n" + "\n".join(grouped[key]))
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str,
    messages: Iterable[str],
    date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse *messages* and return the next version and its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return {
        "previous_version": base_version,
        "version": version,
        "notes": render_release_notes(version, commits, date=date),
    }
