"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type, optional
scope, breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
match the specification are kept as non-conventional commits.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps MINOR and
  a ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.x.y``) every bump shifts down one level, as SemVer
  treats the 0.x minor as the compatibility boundary: a breaking change bumps
  MINOR, and ``feat``/``fix`` bump PATCH;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown sections in a fixed order
(Breaking Changes, Features, Bug Fixes, Other Changes).  Entries within a
section are sorted by scope and subject, so the output does not depend on the
order in which commits were supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional commits, whose ``subject`` is
    the first line of the message.  ``breaking_description`` holds the text
    of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    Raises :class:`ValueError` for a blank message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    rest = [line.rstrip() for line in lines[1:]]
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None, scope=None, subject=header, body="\n".join(rest).strip()
        )

    breaking_description = _breaking_footer(rest)
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body="\n".join(rest).strip(),
    )


def _breaking_footer(lines: list[str]) -> Optional[str]:
    """Return the value of the first ``BREAKING CHANGE`` footer, if any.

    Footers only appear after a blank line separating them from the header;
    a footer value continues until the next footer token or the end.
    """
    if not lines or lines[0].strip():
        # The spec requires a blank line between header and body/footers.
        return None
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        value = [match.group("value").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            value.append(continuation.strip())
        return " ".join(part for part in value if part)
    return None


def _coerce(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _bump_level(commits: list[ConventionalCommit]) -> Optional[str]:
    if any(c.breaking for c in commits):
        return _MAJOR
    if any(c.type == "feat" for c in commits):
        return _MINOR
    if any(c.type == "fix" for c in commits):
        return _PATCH
    return None


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next SemVer version for ``commits`` released after ``base_version``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.
    """
    major, minor, patch = _parse_version(base_version)
    level = _bump_level(_coerce(commits))
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        # Pre-1.0: the minor component is the compatibility boundary.
        level = _MINOR if level == _MAJOR else _PATCH
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.is_conventional:
        return commit.subject
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    elif section == "other":
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return text


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    A breaking commit is listed only under Breaking Changes, described by its
    footer text when present.  Empty sections are omitted.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        section = _section_of(commit)
        grouped[section].append(
            (commit.scope or "", commit.subject, _entry(commit, section))
        )

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for key, title in _SECTIONS:
        if not grouped[key]:
            continue
        lines += ["", f"### {title}", ""]
        lines += [f"- {entry}" for _, _, entry in sorted(grouped[key])]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for ``commits``."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed, date)
