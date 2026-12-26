"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footers, subject).  Messages that do not follow the
  convention are returned with ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commits.  Pre-1.0 (``0.x``)
  versions follow the usual convention: breaking changes bump the minor
  version and features/fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in a
  fixed section order: breaking changes, features, bug fixes, other changes.
- :func:`build_release` combines the above for a base version and messages.

Everything is a pure function of its inputs, so the same input always yields
byte-identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "ConventionalCommit",
    "ReleaseNotes",
    "build_release",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?: #|: )(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are normalised to lower case; ``scope`` is ``None``
    when absent.  ``breaking`` is true when the header has a ``!`` marker or a
    ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer is present.  For
    non-conventional messages ``type`` is ``None``, ``conventional`` is false
    and ``subject`` holds the first line of the message.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_descriptions: tuple[str, ...] = ()
    footers: tuple[tuple[str, str], ...] = ()
    body: str = ""


@dataclass(frozen=True)
class ReleaseNotes:
    """Result of :func:`build_release`."""

    version: str
    markdown: str


def _split_message(message: str) -> tuple[str, list[str]]:
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # Drop leading blank lines before the header.
    while lines and not lines[0].strip():
        lines.pop(0)
    header = lines[0].rstrip() if lines else ""
    return header, lines[1:]


def _parse_footers(rest: Sequence[str]) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Return (footers, body_lines, breaking_descriptions).

    Footers are taken only from the trailing paragraphs of the message, where
    each paragraph starts with a footer line (``Token: value`` or
    ``Token #value``).  Continuation lines join the preceding footer.
    """
    lines = list(rest)
    # Split into paragraphs (lists of line indexes) separated by blank lines.
    paragraphs: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].strip():
            j += 1
        paragraphs.append((i, j))
        i = j
    # Walk backwards over paragraphs that start with a footer line.
    k = len(paragraphs)
    while k > 0 and _FOOTER_RE.match(lines[paragraphs[k - 1][0]]):
        k -= 1
    if k == len(paragraphs):
        return [], lines, []
    region_start = paragraphs[k][0]
    footers: list[tuple[str, str]] = []
    for line in lines[region_start:]:
        if not line.strip():
            continue
        m = _FOOTER_RE.match(line)
        if m:
            token = m.group("token")
            if token.replace(" ", "-").upper() == "BREAKING-CHANGE":
                token = "BREAKING CHANGE"
            footers.append((token, m.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    body_lines = lines[:region_start]
    breaking = [value for token, value in footers if token == "BREAKING CHANGE"]
    return footers, body_lines, breaking


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.  Never raises for malformed input."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    header, rest = _split_message(message)
    match = _HEADER_RE.match(header)
    if not match:
        body = "\n".join(rest).strip()
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header.strip(),
            breaking=False,
            body=body,
        )

    footers, body_lines, breaking_descriptions = _parse_footers(rest)
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip().lower() or None
    commit_type = match.group("type").lower()
    marker = match.group("breaking") is not None
    body = "\n".join(body_lines).strip()
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=commit_type,
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=marker or bool(breaking_descriptions),
        breaking_descriptions=tuple(breaking_descriptions),
        footers=tuple(footers),
        body=body,
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    m = _VERSION_RE.match(version.strip())
    if not m:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(m.group("major")), int(m.group("minor")), int(m.group("patch"))


def _level(commit: ConventionalCommit) -> Optional[str]:
    """Return the SemVer level a commit requests: 'major', 'minor', 'patch' or None."""
    if commit.breaking:
        return "major"
    if commit.conventional and commit.type == "feat":
        return "minor"
    if commit.conventional and commit.type == "fix":
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next version ``'MAJOR.MINOR.PATCH'`` for ``commits``.

    Commits may be parsed :class:`ConventionalCommit` objects or raw messages.
    Rules:

    - breaking change: major bump (``1.2.3 -> 2.0.0``);
    - ``feat``: minor bump (``1.2.3 -> 1.3.0``);
    - ``fix``: patch bump (``1.2.3 -> 1.2.4``);
    - anything else does not release.

    Pre-1.0 versions (``0.x.y``): a breaking change bumps the minor version
    (``0.2.3 -> 0.3.0``) and never jumps to ``1.0.0``; ``feat`` and ``fix``
    bump the patch version (``0.2.3 -> 0.2.4``).

    If no commit requests a release the base version is returned unchanged.
    The result is always rendered without a leading ``v``.
    """
    major, minor, patch = _parse_version(base_version)
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]
    levels = {_level(c) for c in parsed}
    if major == 0:
        if "major" in levels:
            return f"0.{minor + 1}.0"
        if levels & {"minor", "patch"}:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"
    if "major" in levels:
        return f"{major + 1}.0.0"
    if "minor" in levels:
        return f"{major}.{minor + 1}.0"
    if "patch" in levels:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _bullet(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit | str],
    *,
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes.

    Each commit appears once, in the first matching section of: breaking
    changes, features, bug fixes, other changes (which also holds
    non-conventional commits).  Empty sections are omitted.  Commits keep
    their input order within a section.  The heading is
    ``## [version] - date`` (or ``## [version]`` when no date is given) and
    the output ends with a single newline.
    """
    _parse_version(version)
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in parsed:
        groups[_section_key(commit)].append(_bullet(commit))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    if len(lines) == 2:
        lines.append("No changes.")
        lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str,
    messages: Iterable[str],
    *,
    date: Optional[str] = None,
) -> ReleaseNotes:
    """Compute the next version and its release notes from raw messages."""
    parsed = parse_commits(messages)
    version = next_version(base_version, parsed)
    return ReleaseNotes(version=version, markdown=render_release_notes(version, parsed, date=date))
