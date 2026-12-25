"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` splits one commit message into its Conventional Commit
  parts: type, optional scope, the ``!`` breaking marker, the subject and any
  ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages that do not
  follow the convention are kept with ``type=None`` and are never releasable.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list.  Pre-1.0 (``0.y.z``) projects follow the 0.x
  rule: breaking changes and features bump MINOR, fixes bump PATCH.
- :func:`render_release_notes` renders Markdown grouped into Breaking Changes,
  Features, Fixes and Other Changes, in that fixed order.
- :func:`build_release` combines the three steps.

Everything is pure and deterministic: the same inputs always yield the same
output, and entries keep their input order within each group.
"""

from __future__ import annotations

import datetime as _datetime
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "BREAKING_HEADING",
    "FEATURE_HEADING",
    "FIX_HEADING",
    "OTHER_HEADING",
    "ParsedCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

BREAKING_HEADING = "Breaking Changes"
FEATURE_HEADING = "Features"
FIX_HEADING = "Fixes"
OTHER_HEADING = "Other Changes"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*?)[ \t]*$")
_BASE_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_FEATURE_TYPE = "feat"
_FIX_TYPE = "fix"


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message split into its Conventional Commit parts.

    ``type`` is lower-cased and ``None`` for non-conventional messages, in
    which case ``subject`` is the first line of the message verbatim and
    ``conventional`` is ``False``.  ``breaking`` is true for a ``!`` marker or
    any ``BREAKING CHANGE``/``BREAKING-CHANGE`` footer; ``breaking_notes``
    holds the footer texts in message order.
    """

    raw: str
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_notes: tuple[str, ...] = field(default=())

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    Raises :class:`ValueError` for a message that is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message is empty")
    lines = text.split("\n")
    first = lines[0].rstrip()
    rest = lines[1:]

    breaking_notes: list[str] = []
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line.rstrip())
        if footer:
            breaking_notes.append(footer.group("text"))
    body = "\n".join(rest).strip("\n").strip()

    header = _HEADER_RE.match(first)
    if header is None:
        return ParsedCommit(
            raw=message,
            type=None,
            scope=None,
            subject=first.strip(),
            body=body,
            breaking=bool(breaking_notes),
            breaking_notes=tuple(breaking_notes),
        )

    scope = header.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    breaking = bool(header.group("bang")) or bool(breaking_notes)
    return ParsedCommit(
        raw=message,
        type=header.group("type").lower(),
        scope=scope,
        subject=header.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_notes=tuple(breaking_notes),
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def bump_level(commits: Iterable[ParsedCommit]) -> str | None:
    """Return the strongest SemVer bump implied by ``commits``.

    ``"major"``, ``"minor"``, ``"patch"`` or ``None`` when no commit is
    releasable.  Only the caller decides how the level maps onto a 0.x
    version; see :func:`next_version`.
    """
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == _FEATURE_TYPE:
            candidate = "minor"
        elif commit.type == _FIX_TYPE:
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def _parse_base(version: str) -> tuple[int, int, int]:
    match = _BASE_VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Compute the next SemVer version after ``base_version``.

    Rules:

    - ``>= 1.0.0``: breaking -> major, feature -> minor, fix -> patch.
    - ``0.y.z`` (pre-1.0): breaking -> minor (``0.y+1.0``), feature -> minor,
      fix -> patch.  A breaking change never moves a 0.x project to 1.0.0.
    - No releasable commit: the base version is returned unchanged.

    The base may carry a leading ``v``; the result never does.
    """
    major, minor, patch = _parse_base(base_version)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level in ("major", "minor"):
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry_line(commit: ParsedCommit) -> str:
    subject = " ".join(commit.subject.split())
    if not commit.conventional:
        subject = " ".join(commit.raw.split())
        return f"- {subject}"
    if commit.scope:
        return f"- **{commit.scope}:** {subject}"
    return f"- {subject}"


def render_release_notes(
    version: str, date: str, commits: Iterable[ParsedCommit]
) -> str:
    """Render a Markdown release section for ``version``.

    ``date`` must be an ISO ``YYYY-MM-DD`` calendar date.  Breaking commits
    appear only under Breaking Changes; other commits are grouped by type.
    Empty groups are omitted.  Output ends with a single newline.
    """
    try:
        _datetime.date.fromisoformat(date)
    except (TypeError, ValueError):
        raise ValueError(f"date must be YYYY-MM-DD, got {date!r}") from None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"date must be YYYY-MM-DD, got {date!r}")

    groups: dict[str, list[str]] = {
        BREAKING_HEADING: [],
        FEATURE_HEADING: [],
        FIX_HEADING: [],
        OTHER_HEADING: [],
    }
    for commit in commits:
        if commit.breaking:
            key = BREAKING_HEADING
        elif commit.type == _FEATURE_TYPE:
            key = FEATURE_HEADING
        elif commit.type == _FIX_TYPE:
            key = FIX_HEADING
        else:
            key = OTHER_HEADING
        groups[key].append(_entry_line(commit))

    lines = [f"## [{version}] - {date}", ""]
    for heading, entries in groups.items():
        if not entries:
            continue
        lines.append(f"### {heading}")
        lines.append("")
        lines.extend(entries)
        lines.append("")
    if len(lines) == 2:
        lines.append("_No changes._")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str, date: str, messages: Sequence[str]
) -> Release:
    """Parse ``messages``, compute the next version and render its notes."""
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    notes = render_release_notes(version, date, commits)
    return Release(version=version, bump=bump_level(commits), notes=notes)
