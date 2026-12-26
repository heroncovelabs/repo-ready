"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, subject and breaking-change markers (a ``!`` before the colon and/or
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers).  Messages whose header
does not follow the convention are kept as non-conventional commits so they
can still be listed in the release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps MINOR
  and a ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not yet stable, so a
  breaking change bumps MINOR instead of MAJOR, ``feat`` still bumps MINOR
  and ``fix`` bumps PATCH;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release and leaves the version unchanged.

``render_release_notes`` produces grouped Markdown ordered as Breaking
Changes, Features, Bug Fixes and Other Changes.  Entries within a group are
sorted (by scope and subject, or by the full header for Other Changes), so
the output does not depend on commit order.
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
    r"(?:\(\s*(?P<scope>[^()\s][^()]*?)\s*\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``breaking`` is ``False``) for messages whose
    header does not follow the Conventional Commits format; ``subject`` then
    holds the whole first line.
    """

    header: str
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(header=header, type=None, scope=None, subject=header)

    notes = _breaking_notes(lines[1:])
    return ConventionalCommit(
        header=header,
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"],
        breaking=bool(match["bang"]) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, joining continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            collecting = footer["token"] in _BREAKING_TOKENS
            if collecting:
                notes.append([footer["value"].strip()])
        elif not line.strip():
            collecting = False
        elif collecting:
            notes[-1].append(line.strip())
    joined = (" ".join(part for part in parts if part) for parts in notes)
    return tuple(note for note in joined if note)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` must be a plain ``MAJOR.MINOR.PATCH`` string; a
    :class:`ValueError` is raised otherwise.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type == "fix" for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "other":
        return f"- {commit.header}"
    scope = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {scope}{commit.subject}"]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return "\n".join(lines)


def _sort_key(commit: ConventionalCommit, section: str) -> tuple[str, str, str]:
    if section == "other":
        return ("", commit.header.lower(), commit.header)
    return (commit.scope or "", commit.subject.lower(), commit.header)


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", followed by
    their footer notes as nested bullets.  Empty groups are omitted.
    """
    title = f"## {version}" + (f" ({date})" if date else "")
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        groups[_section_of(commit)].append(commit)

    blocks = [title]
    for key, heading in _SECTIONS:
        if groups[key]:
            ordered = sorted(groups[key], key=lambda c: _sort_key(c, key))
            entries = [_entry(c, key) for c in ordered]
            blocks.append(f"### {heading}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
