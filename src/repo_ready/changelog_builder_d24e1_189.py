"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_
specification: ``type``, optional ``(scope)``, the ``!`` breaking marker,
the subject, and the trailing footers (including ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:``).  Messages whose header does not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix`` or
  ``perf`` bumps PATCH;
- before 1.0.0 (``0.y.z``) the bump is shifted down one level, following
  the convention that MINOR is the breaking position: a breaking change
  bumps MINOR and a ``feat``/``fix``/``perf`` bumps PATCH;
- when no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown release notes with the
sections in a fixed order (breaking changes, features, fixes, other
changes).  Entries within a section are sorted by scope and subject, so the
output depends only on the set of commits, not on the order they are given.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*\S)\s*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z0-9-]+)"
    r"(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")

_SECTION_BREAKING = "⚠ BREAKING CHANGES"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For a non-conventional message ``type`` and ``scope`` are ``None``,
    ``subject`` is the first line of the message and ``breaking`` is false.
    ``breaking_notes`` holds the ``BREAKING CHANGE`` footer texts, or the
    subject when the change is only marked breaking with ``!``.
    """

    header: str
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    body: str
    footers: tuple[tuple[str, str], ...]
    conventional: bool


def _split_paragraphs(lines: list[str]) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)
    return paragraphs


def _parse_footers(paragraph: list[str]) -> list[tuple[str, str]] | None:
    """Parse a footer paragraph, or return ``None`` if it is not one."""
    if not _FOOTER_RE.match(paragraph[0]):
        return None
    footers: list[tuple[str, str]] = []
    for line in paragraph:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match["token"], match["value"].strip()))
        else:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return footers


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            header=header,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_notes=(),
            body="\n".join(lines[1:]).strip(),
            footers=(),
            conventional=False,
        )

    paragraphs = _split_paragraphs(lines[1:])
    footers = _parse_footers(paragraphs[-1]) if paragraphs else None
    if footers is None:
        footers = []
    else:
        paragraphs = paragraphs[:-1]
    body = "\n\n".join("\n".join(p) for p in paragraphs)

    scope = (match["scope"] or "").strip() or None
    subject = match["subject"].strip()
    notes = [value for token, value in footers if token in _BREAKING_TOKENS]
    breaking = bool(match["bang"]) or bool(notes)
    if breaking and not notes:
        notes = [subject]
    return ConventionalCommit(
        header=header,
        type=match["type"].lower(),
        scope=scope,
        subject=subject,
        breaking=breaking,
        breaking_notes=tuple(notes),
        body=body,
        footers=tuple(footers),
        conventional=True,
    )


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_level(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no release."""
    major, _, _ = _parse_version(base_version)
    rank = -1
    for commit in _coerce(commits):
        if commit.breaking:
            rank = max(rank, 2)
        elif commit.type in _MINOR_TYPES:
            rank = max(rank, 1)
        elif commit.type in _PATCH_TYPES:
            rank = max(rank, 0)
    if rank < 0:
        return None
    if major == 0:
        rank = max(rank - 1, 0)
    return _LEVELS[rank]


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base_version`` for ``commits``."""
    major, minor, patch = _parse_version(base_version)
    level = bump_level(base_version, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> tuple[str, str, str]:
    scope = commit.scope or ""
    line = f"- **{scope}:** {text}" if scope else f"- {text}"
    return scope, text, line


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[str, str, str]]] = {
        _SECTION_BREAKING: [],
        _SECTION_FEATURES: [],
        _SECTION_FIXES: [],
        _SECTION_OTHER: [],
    }
    for commit in _coerce(commits):
        for note in commit.breaking_notes:
            sections[_SECTION_BREAKING].append(_entry(commit, note))
        if commit.type == "feat":
            sections[_SECTION_FEATURES].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            sections[_SECTION_FIXES].append(_entry(commit, commit.subject))
        else:
            sections[_SECTION_OTHER].append(("", commit.header, f"- {commit.header}"))

    title = f"## {version}" + (f" ({date})" if date else "")
    out = [title]
    for name, entries in sections.items():
        if entries:
            out += ["", f"### {name}", ""]
            out += [line for _, _, line in sorted(entries)]
    if len(out) == 1:
        out += ["", "No changes."]
    return "\n".join(out) + "\n"


def build_release(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> dict[str, Any]:
    """Compute the next version and its release notes in one call."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return {
        "version": version,
        "bump": bump_level(base_version, parsed),
        "notes": render_release_notes(version, parsed, date),
    }
