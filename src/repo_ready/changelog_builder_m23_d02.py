"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are kept, flagged as non-conventional, and never trigger a bump.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` renders grouped Markdown release notes with the
sections ordered Breaking Changes, Features, Fixes, Other Changes.  Entries
within a section are sorted, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    is_conventional: bool = True


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message according to Conventional Commits 1.0.0."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, is_conventional=False
        )

    scope = (match.group("scope") or "").strip() or None
    breaking_note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commit(commit: CommitLike) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next SemVer version implied by ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.  While MAJOR is ``0`` a
    breaking change bumps MINOR instead of MAJOR.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (
        int(match.group(part)) for part in ("major", "minor", "patch")
    )

    parsed = [_as_commit(commit) for commit in commits]
    if any(commit.breaking for commit in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_note:
        text = f"{commit.subject}: {commit.breaking_note}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.type:
        text = f"{commit.type}: {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes.  Empty sections
    are omitted; with no commits at all a ``_No changes._`` line is emitted.
    """
    heading = f"## {version}" + (f" ({date})" if date else "")
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in map(_as_commit, commits):
        section = _section_of(commit)
        grouped[section].append(_entry(commit, section))

    blocks = [heading]
    for key, title in _SECTIONS:
        if grouped[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(sorted(grouped[key])))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
