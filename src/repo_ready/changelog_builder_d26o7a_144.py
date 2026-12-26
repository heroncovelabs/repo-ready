"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers,
  subject). Messages that do not follow the convention are returned with
  ``conventional=False`` and are never treated as breaking.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list. Breaking changes bump the major version; features bump
  the minor version; fixes and performance changes bump the patch version.
  Pre-1.0 (``0.x.y``) rules apply when the base major version is ``0``: a
  breaking change bumps the minor version (the major version is not yet
  stable), a feature bumps the minor version, and a fix bumps the patch.
- :func:`render_release_notes` renders grouped Markdown in a fixed order:
  breaking changes, features, bug fixes, other changes.

All output is deterministic: the result does not depend on the input order of
the commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "NextVersion",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?: #|: )(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)

# Release-notes section order (first listed first).
_SECTION_ORDER = ("breaking", "feat", "fix", "other")
_SECTION_TITLES = {
    "breaking": "Breaking Changes",
    "feat": "Features",
    "fix": "Bug Fixes",
    "other": "Other Changes",
}
_BUMP_RANK = {"patch": 0, "minor": 1, "major": 2}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased type and the scope as written
    (``None`` when absent). For non-conventional messages ``type`` is ``None``
    and ``subject`` is the first line of the message.
    """

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    bang: bool = False
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    body: str = ""

    @property
    def breaking(self) -> bool:
        """True for a ``!`` marker or any ``BREAKING CHANGE`` footer."""
        return self.bang or bool(self.breaking_notes)


@dataclass(frozen=True)
class NextVersion:
    """Result of :func:`next_version`. ``bump`` is ``None`` when nothing releasable."""

    base: str
    version: str
    bump: Optional[str]


def _split_message(message: str) -> tuple[str, list[str]]:
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # Drop leading blank lines before the header.
    while lines and not lines[0].strip():
        lines.pop(0)
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    while rest and not rest[-1].strip():
        rest.pop()
    return header, rest


def _parse_footers(rest: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Split trailing footer paragraphs from the body.

    A footer block is the last paragraph (after a blank line) whose lines all
    look like ``Token: value`` or ``Token #value``. Continuation lines that are
    indented or do not match a footer belong to the preceding footer value.
    """
    if not rest:
        return [], []
    # Find the start of the final paragraph.
    start = len(rest)
    while start > 0 and rest[start - 1].strip():
        start -= 1
    paragraph = rest[start:]
    if not paragraph or not _FOOTER_RE.match(paragraph[0]):
        return [], rest
    footers: list[tuple[str, str]] = []
    for line in paragraph:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers and line[:1] in (" ", "\t"):
            token, value = footers[-1]
            footers[-1] = (token, f"{value} {line.strip()}".strip())
        else:
            # Not a footer paragraph; treat it all as body text.
            return [], rest
    body = rest[:start]
    while body and not body[-1].strip():
        body.pop()
    return footers, body


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message into a :class:`ParsedCommit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    header, rest = _split_message(message)
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(raw=message, subject=header, conventional=False)

    footers, body_lines = _parse_footers(rest)
    breaking_notes = tuple(
        value for token, value in footers if _BREAKING_TOKEN_RE.match(token)
    )
    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        bang=match.group("breaking") is not None,
        breaking_notes=breaking_notes,
        footers=tuple(footers),
        body="\n".join(body_lines).strip(),
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse many commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def _parse_base(base: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(base.strip() if isinstance(base, str) else "")
    if not match:
        raise ValueError(f"invalid SemVer base version: {base!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _classify(commit: ParsedCommit, pre_1_0: bool) -> Optional[str]:
    """Return the bump level a single commit requests, or ``None``."""
    if not commit.conventional:
        return None
    if commit.breaking:
        return "minor" if pre_1_0 else "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in ("fix", "perf"):
        return "patch"
    return None


def next_version(base: str, commits: Sequence[ParsedCommit]) -> NextVersion:
    """Compute the next SemVer version for ``base`` given ``commits``.

    ``commits`` may be :class:`ParsedCommit` objects or raw message strings.
    Pre-release and build metadata on ``base`` are dropped; the next version is
    always a plain ``MAJOR.MINOR.PATCH``. With no releasable commits the base
    core version is returned unchanged with ``bump=None``.
    """
    major, minor, patch = _parse_base(base)
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    pre_1_0 = major == 0

    bump: Optional[str] = None
    for commit in parsed:
        level = _classify(commit, pre_1_0)
        if level is not None and (bump is None or _BUMP_RANK[level] > _BUMP_RANK[bump]):
            bump = level

    if bump == "major":
        major, minor, patch = major + 1, 0, 0
    elif bump == "minor":
        minor, patch = minor + 1, 0
    elif bump == "patch":
        patch += 1
    version = f"{major}.{minor}.{patch}"
    return NextVersion(base=base, version=version, bump=bump)


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking and commit.conventional:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type in ("fix", "perf"):
        return "fix"
    return "other"


def _entry_line(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.conventional and commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    commits: Iterable[ParsedCommit | str],
    version: Optional[str] = None,
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes.

    Sections appear in the order breaking changes, features, bug fixes, other
    changes; empty sections are omitted. Entries inside a section are sorted by
    scope, then subject, so the output does not depend on input order. Breaking
    changes list each ``BREAKING CHANGE`` note under the entry (or a ``!``
    marker note when the breaking change has no footer).
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    grouped: dict[str, list[ParsedCommit]] = {key: [] for key in _SECTION_ORDER}
    for commit in parsed:
        grouped[_section_for(commit)].append(commit)

    if version is None:
        heading = "## Unreleased"
    elif date:
        heading = f"## [{version}] - {date}"
    else:
        heading = f"## [{version}]"
    lines = [heading]

    for key in _SECTION_ORDER:
        entries = grouped[key]
        if not entries:
            continue
        entries.sort(key=lambda c: (c.scope or "", c.subject, c.raw))
        lines.append("")
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        for commit in entries:
            lines.append(_entry_line(commit))
            if key == "breaking":
                if commit.breaking_notes:
                    for note in commit.breaking_notes:
                        lines.append(f"  - BREAKING CHANGE: {note}")
                else:
                    lines.append("  - BREAKING CHANGE (`!` marker)")
    return "\n".join(lines) + "\n"


def build_release(
    base: str,
    commits: Iterable[ParsedCommit | str],
    date: Optional[str] = None,
) -> tuple[NextVersion, str]:
    """Return ``(NextVersion, release_notes_markdown)`` for a release."""
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    result = next_version(base, parsed)
    notes = render_release_notes(parsed, version=result.version, date=date)
    return result, notes
