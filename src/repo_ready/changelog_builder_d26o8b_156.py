"""Conventional Commits parser with SemVer next-version and release notes.

``parse_commit`` splits a commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ specification into its
type, optional scope, subject and breaking-change information (a ``!``
before the colon and/or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages whose header does not follow the convention are still
accepted and reported as non-conventional.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR (MINOR while the version is ``0.x``);
- a ``feat`` commit bumps MINOR;
- a ``fix`` or ``perf`` commit bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries keep the
order of the input commits, so the same input always renders the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message.

    Raises :class:`ValueError` if the message is empty or blank.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` for the given commit messages.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.  Raises :class:`ValueError` for any
    other base version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type in _MINOR_TYPES for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type in _PATCH_TYPES for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using their
    footer note when present.  Empty sections are omitted.
    """
    sections: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in map(parse_commit, messages):
        if commit.breaking:
            section = "Breaking Changes"
            text = commit.breaking_note or commit.subject
        elif commit.type in _MINOR_TYPES:
            section, text = "Features", commit.subject
        elif commit.type == "fix":
            section, text = "Bug Fixes", commit.subject
        else:
            section, text = "Other Changes", commit.subject
        prefix = f"**{commit.scope}:** " if commit.scope else ""
        sections[section].append(f"- {prefix}{text}")

    out = [f"## {version}"]
    for title, entries in sections.items():
        if entries:
            out.extend(["", f"### {title}", "", *entries])
    return "\n".join(out) + "\n"
