"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not match the convention are kept as non-conventional
commits instead of being rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps MINOR
  and a ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not yet stable, so a
  breaking change bumps MINOR and both ``feat`` and ``fix`` bump PATCH;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  require a release and leaves the version unchanged.

``render_release_notes`` renders grouped Markdown in a fixed section order
(breaking changes, features, fixes, other changes).  Entries keep the order
of the input commits, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ParsedCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*?)[ \t]*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A commit message split into its Conventional Commits parts.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the stripped first line of the message.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


CommitLike = Union[str, ParsedCommit]


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message into a :class:`ParsedCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body_lines: list[str]) -> Optional[str]:
    """Return the text of the first ``BREAKING CHANGE`` footer, if present.

    The footer value continues on following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text")] if match.group("text") else []
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def _as_parsed(commits: Iterable[CommitLike]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    Raises :class:`ValueError` if ``base_version`` is not a plain
    ``MAJOR.MINOR.PATCH`` version.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _as_parsed(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_description:
        text = commit.breaking_description
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_release_notes(version: str, commits: Iterable[CommitLike]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under the breaking-changes section,
    using the footer description when one is given.  Empty sections are
    omitted.
    """
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_parsed(commits):
        grouped[_section_of(commit)].append(_entry(commit))

    blocks = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(grouped[key]))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base_version: str, commits: Iterable[CommitLike]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``commits`` after ``base_version``."""
    parsed = _as_parsed(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)
