"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (the ``!`` after the
type/scope and the ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages that do not follow the convention are kept as non-conventional
commits rather than rejected.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` renders Markdown release notes grouped, in this
fixed order, into Breaking Changes, Features, Bug Fixes and Other Changes.
Within a group commits keep their input order, so identical input always
yields identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages; their whole first
    line becomes ``subject``.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or the subject when the break is only
    signalled with ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    footer_note = _breaking_footer(lines[1:])
    bang = match.group("breaking") is not None
    subject = match.group("subject")
    scope = match.group("scope")
    breaking = bang or footer_note is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=subject,
        breaking=breaking,
        breaking_note=footer_note or (subject if breaking else None),
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part) or None
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``, which is not echoed in the result.
    While ``MAJOR`` is ``0`` a breaking change only bumps ``MINOR``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.breaking_note if section == "breaking" else commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes.  Empty groups
    are omitted; with no commits at all a placeholder line is emitted.
    """
    heading = f"## {version}" + (f" ({date})" if date else "")
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        key = _section_key(commit)
        groups[key].append(_entry(commit, key))

    blocks = [heading]
    for key, title in _SECTIONS:
        if groups[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(groups[key]))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"
