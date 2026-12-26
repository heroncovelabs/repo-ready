"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` splits a commit message into ``type``, optional
  ``scope``, the ``!`` breaking marker, the subject and any
  ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footers.  Messages that do not
  follow the convention are kept with ``type`` set to ``None``.
- :func:`bump_kind` and :func:`next_version` compute the next
  ``MAJOR.MINOR.PATCH`` version.  Breaking changes bump MAJOR (MINOR while the
  major version is ``0``), ``feat`` bumps MINOR (MINOR is treated as breaking
  for ``0.x``, so it bumps MINOR there too), ``fix`` bumps PATCH, and anything
  else leaves the version unchanged.
- :func:`render_release_notes` renders grouped Markdown: breaking changes,
  features, fixes, then other changes.  Output depends only on its inputs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Optional

__all__ = [
    "BumpKind",
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "bump_kind",
    "next_version",
    "render_release_notes",
]

BumpKind = Literal["major", "minor", "patch"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": "
    r"(?P<subject>\S.*)$"
)
_FOOTER_START_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::\s?| #)(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages, in which case
    ``subject`` is the first line of the message.  ``breaking`` is true when
    the header has ``!`` or a ``BREAKING CHANGE`` footer is present.
    ``breaking_notes`` holds the footer descriptions, in order.
    """

    raw: str
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = field(default=())
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _split_footers(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and ``(token, value)`` footers."""
    body: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footer = False
    for line in lines:
        match = _FOOTER_START_RE.match(line)
        if match:
            in_footer = True
            footers.append((match.group("token"), match.group("value").strip()))
        elif in_footer and line.strip():
            # Continuation of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        elif in_footer:
            # A blank line ends the footer block.
            in_footer = False
            body.append(line)
        else:
            body.append(line)
    return body, footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message`` (subject, optional body and footers).

    Raises ``ValueError`` if the message is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message is empty")

    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    match = _HEADER_RE.match(header)

    if match is None:
        commit_type: Optional[str] = None
        scope: Optional[str] = None
        subject = header
        bang = False
    else:
        commit_type = match.group("type")
        scope = match.group("scope")
        subject = match.group("subject").strip()
        bang = match.group("bang") is not None

    body_lines, footers = _split_footers(rest)
    notes = tuple(value for token, value in footers if _BREAKING_TOKEN_RE.match(token))
    breaking = bang or bool(notes)
    body = "\n".join(body_lines).strip("\n")

    return ParsedCommit(
        raw=message,
        type=commit_type,
        scope=scope,
        subject=subject,
        breaking=breaking,
        breaking_notes=notes,
        body=body,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse each message, preserving input order."""
    return [parse_commit(message) for message in messages]


def _parse_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def bump_kind(commits: Iterable[ParsedCommit], base_version: str) -> Optional[BumpKind]:
    """Return the bump implied by ``commits`` for ``base_version``, or ``None``.

    Pre-1.0 rules (``major == 0``): a breaking change bumps MINOR, and a
    ``feat`` bumps MINOR; ``fix`` bumps PATCH.  From 1.0 on, breaking changes
    bump MAJOR.
    """
    major, _minor, _patch = _parse_semver(base_version)
    has_breaking = False
    has_feat = False
    has_fix = False
    for commit in commits:
        if commit.breaking:
            has_breaking = True
        if commit.type == "feat":
            has_feat = True
        elif commit.type == "fix":
            has_fix = True

    if has_breaking:
        return "major" if major > 0 else "minor"
    if has_feat:
        return "minor"
    if has_fix:
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    Returns ``base_version`` (normalised without a leading ``v``) when no
    commit warrants a release.  Raises ``ValueError`` for a malformed base.
    """
    major, minor, patch = _parse_semver(base_version)
    kind = bump_kind(commits, base_version)
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry_text(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}**: {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, in the first matching group: breaking changes
    (listing the footer text when present, else the subject), features,
    fixes, then other changes.  Empty groups are omitted and commits keep
    their input order within a group.  ``date`` is written into the heading
    when given.
    """
    _parse_semver(version)
    commits = list(commits)

    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            if commit.breaking_notes:
                for note in commit.breaking_notes:
                    prefix = f"**{commit.scope}**: " if commit.scope else ""
                    breaking.append(f"- {prefix}{note}")
            else:
                breaking.append(_entry_text(commit))
        elif commit.type == "feat":
            features.append(_entry_text(commit))
        elif commit.type == "fix":
            fixes.append(_entry_text(commit))
        else:
            other.append(_entry_text(commit))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]

    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other Changes", other),
    ]
    rendered = False
    for title, items in sections:
        if not items:
            continue
        rendered = True
        lines.extend([f"### {title}", ""])
        lines.extend(items)
        lines.append("")
    if not rendered:
        lines.extend(["_No notable changes._", ""])
    return "\n".join(lines)
