"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` splits a commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ specification into its
type, optional scope, subject and breaking-change markers (a ``!`` before
the colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages whose first line does not match the ``type(scope)!: subject``
header are still returned, flagged as non-conventional.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR (MINOR while the base is ``0.x``, since a
  pre-1.0 API is not considered stable);
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` bumps PATCH;
- otherwise the base version is returned unchanged.

``render_release_notes`` renders the commits as Markdown grouped into
breaking changes, features, bug fixes and other changes (in that order).
Entries are sorted within each group, so the output depends only on the
set of commits, not on the order they were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional messages,
    whose ``subject`` is simply the first line of the message.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if
    any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().replace("\r\n", "\n").split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    description = _breaking_footer(lines[1:])
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        breaking=bool(match["bang"]) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from the lines after the header.

    Footers only start after a blank line; a footer's value continues on
    the following lines until the next footer token.
    """
    blanks = [index for index, line in enumerate(lines) if not line.strip()]
    if not blanks:
        return None
    collected: list[str] | None = None
    for line in lines[blanks[0] + 1 :]:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            collected = [footer["text"]]
        elif collected is not None:
            if _FOOTER_TOKEN_RE.match(line):
                break
            collected.append(line)
    if collected is None:
        return None
    return "\n".join(collected).strip()


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))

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


def _group(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, group: str) -> str:
    if group == "other" and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_description:
        entry += "\n  - " + " ".join(commit.breaking_description.split())
    return entry


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    heading = f"## {version} - {date}" if date else f"## {version}"
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _GROUPS}
    for commit in _coerce(commits):
        grouped[_group(commit)].append(commit)

    sections = [heading]
    for key, title in _GROUPS:
        if grouped[key]:
            entries = sorted(grouped[key], key=_sort_key)
            body = "\n".join(_entry(commit, key) for commit in entries)
            sections.append(f"### {title}\n\n{body}")
    if len(sections) == 1:
        sections.append("_No changes._")
    return "\n\n".join(sections) + "\n"
