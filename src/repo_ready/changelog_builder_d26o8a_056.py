"""Conventional Commits parser with a deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (the ``!`` after the
type/scope and the ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages whose header does not follow the convention are still returned, with
``conventional`` set to ``False`` and the first line kept as the subject.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

While the major version is ``0`` the public API is not considered stable, so
a breaking change bumps the minor version instead of producing ``1.0.0``.

``render_release_notes`` produces grouped Markdown release notes with the
sections ordered Breaking Changes, Features, Fixes, Other Changes.  Entries
within a section are sorted by scope and subject, so the output depends only
on the set of commits and not on the order they were listed in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}

_SECTION_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages; the
    type is normalized to lower case.  ``breaking_note`` holds the text of the
    ``BREAKING CHANGE`` footer, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of a ``BREAKING CHANGE`` footer, joining continuations."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    level: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if level is None or _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following *base* given *commits*.

    *base* must be a plain ``MAJOR.MINOR.PATCH`` version; anything else
    raises :class:`ValueError`.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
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


def _entry(commit: ConventionalCommit, section: int) -> str:
    if section == 3 and commit.conventional:
        scope = f"({commit.scope})" if commit.scope else ""
        line = f"- {commit.type}{scope}: {commit.subject}"
    elif commit.scope:
        line = f"- **{commit.scope}:** {commit.subject}"
    else:
        line = f"- {commit.subject}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        line += f"\n  - {commit.breaking_note}"
    return line


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render grouped Markdown release notes for *version*."""
    sections: list[list[ConventionalCommit]] = [[] for _ in _SECTION_TITLES]
    for commit in _coerce(commits):
        if commit.subject:
            sections[_section_index(commit)].append(commit)

    out = [f"## {version}", ""]
    for index, (title, entries) in enumerate(zip(_SECTION_TITLES, sections)):
        if not entries:
            continue
        entries.sort(
            key=lambda c: (
                c.scope or "",
                c.type or "",
                c.subject,
                c.breaking_note or "",
            )
        )
        out.append(f"### {title}")
        out.append("")
        out.extend(_entry(commit, index) for commit in entries)
        out.append("")
    if len(out) == 2:
        out.extend(["No changes.", ""])
    return "\n".join(out)
