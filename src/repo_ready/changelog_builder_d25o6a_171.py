"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
follow the ``type(scope)!: subject`` shape are still returned, flagged as
non-conventional, so callers never lose a commit.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` onwards a breaking change bumps MAJOR, a ``feat`` bumps
  MINOR and a ``fix`` or ``perf`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) every bump shifts down one level, as SemVer
  treats the public API as unstable: a breaking change bumps MINOR and a
  ``feat``, ``fix`` or ``perf`` bumps PATCH;
- other types and non-conventional commits do not bump the version.

``render_release_notes`` renders grouped Markdown release notes with the
sections Breaking Changes, Features, Bug Fixes and Other Changes, in that
order.  Entries within a section are sorted by scope and subject, so the
output does not depend on the order of the input commits.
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
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?:[ \t]+(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTION_TITLES = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the ``BREAKING CHANGE`` footer text when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    A footer value continues over following lines until the next footer
    token or the end of the message.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` implied by ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.  When no commit warrants a bump the
    base version is returned unchanged.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(commit) for commit in _coerce(commits)), default=0)
    if major == 0 and level > _PATCH:
        level -= 1

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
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


def _format_entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_description:
        text = f"{commit.subject}: {commit.breaking_description}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Breaking commits are listed only under Breaking Changes, together with
    their footer description when present.  Empty sections are omitted.
    """
    sections: list[list[ConventionalCommit]] = [[] for _ in _SECTION_TITLES]
    for commit in _coerce(commits):
        sections[_section_index(commit)].append(commit)

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    blocks = [heading]
    for title, entries in zip(_SECTION_TITLES, sections):
        if not entries:
            continue
        entries.sort(
            key=lambda c: (c.scope or "", c.subject, c.breaking_description or "")
        )
        lines = [f"### {title}", ""]
        lines.extend(_format_entry(commit) for commit in entries)
        blocks.append("\n".join(lines))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
