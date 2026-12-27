"""Conventional Commits parsing and deterministic SemVer release building.

``parse_commit`` splits one commit message into its Conventional Commits
parts: type, optional scope, the ``!`` breaking marker, the subject
description, body, and footers (including ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:``).  Messages that do not follow the convention are still
returned, with ``conventional=False``, so they can be listed as other changes.

``next_version`` computes the next SemVer version from a base ``MAJOR.MINOR.PATCH``
version and a list of commit messages.  Rules:

* a breaking change bumps MAJOR (MINOR while the major version is ``0``);
* a ``feat`` bumps MINOR (PATCH while the major version is ``0``);
* a ``fix`` or ``perf`` bumps PATCH;
* any other type, or a non-conventional message, does not release by itself.

``render_release_notes`` renders deterministic Markdown grouped into
Breaking Changes, Features, Fixes and Other Changes, in that order.
``build_release`` ties the two together.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "BUMP_LEVELS",
    "GROUP_ORDER",
    "ParsedCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

GROUP_ORDER = ("Breaking Changes", "Features", "Fixes", "Other Changes")
BUMP_LEVELS = ("none", "patch", "minor", "major")
_BUMP_RANK = {level: rank for rank, level in enumerate(BUMP_LEVELS)}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, in which
    case ``description`` holds the whole subject line.  ``scope`` is ``None``
    when absent.  ``breaking`` is true for a ``!`` marker or a breaking footer.
    """

    subject: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    breaking: bool
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def group(self) -> str:
        """Return the release-note group title for this commit."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type in ("fix", "perf"):
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    version: str
    bump: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message (subject, optional body and footers)."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    subject = lines[0].strip()
    rest = "\n".join(lines[1:]).strip("\n")

    paragraphs = [p for p in re.split(r"\n[ \t]*\n", rest) if p.strip()] if rest else []
    footers: list[tuple[str, str]] = []
    body_paragraphs = paragraphs
    if paragraphs and _FOOTER_RE.match(paragraphs[-1].split("\n", 1)[0]):
        footers = _parse_footers(paragraphs[-1])
        body_paragraphs = paragraphs[:-1]
    body = "\n\n".join(p.strip("\n") for p in body_paragraphs).strip()

    header = _HEADER_RE.match(subject)
    if header is None:
        return ParsedCommit(
            subject=subject,
            conventional=False,
            type=None,
            scope=None,
            description=subject,
            breaking=any(tok in _BREAKING_TOKENS for tok, _ in footers),
            body=body,
            footers=tuple(footers),
        )

    breaking = bool(header.group("bang")) or any(tok in _BREAKING_TOKENS for tok, _ in footers)
    scope = header.group("scope")
    return ParsedCommit(
        subject=subject,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope.strip() if scope is not None and scope.strip() else None,
        description=header.group("description").strip(),
        breaking=breaking,
        body=body,
        footers=tuple(footers),
    )


def _parse_footers(block: str) -> list[tuple[str, str]]:
    footers: list[tuple[str, str]] = []
    for line in block.split("\n"):
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers:
            # Continuation line of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return footers


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_level(commits: Iterable[ParsedCommit], base_version: str | None = None) -> str:
    """Return the required bump (``none``, ``patch``, ``minor`` or ``major``).

    When ``base_version`` is given with major ``0``, breaking changes give a
    ``minor`` bump and features give a ``patch`` bump, as pre-1.0 SemVer allows.
    """
    pre_1_0 = base_version is not None and _parse_version(base_version)[0] == 0
    level = "none"
    for commit in commits:
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            candidate = "patch" if pre_1_0 else "minor"
        elif commit.type in ("fix", "perf"):
            candidate = "patch"
        else:
            candidate = "none"
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, bump)`` for ``base_version`` and commit messages.

    If no commit requires a release the base version is returned unchanged
    with bump ``none``.  The result has no ``v`` prefix.
    """
    major, minor, patch = _parse_version(base_version)
    commits = [parse_commit(m) for m in messages]
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0", level
    if level == "minor":
        return f"{major}.{minor + 1}.0", level
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}", level
    return f"{major}.{minor}.{patch}", level


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit],
    date: str | None = None,
) -> str:
    """Render a Markdown release section for ``version``.

    Groups appear in :data:`GROUP_ORDER`; empty groups are omitted and entries
    keep their input order, so output is deterministic for a given input.
    """
    heading = f"## [{version.lstrip('v')}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]
    for title in GROUP_ORDER:
        entries = [c for c in commits if c.group == title]
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in entries:
            text = commit.description if commit.conventional else commit.subject
            if commit.conventional and commit.scope:
                text = f"**{commit.scope}**: {text}"
            lines.append(f"- {text}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Sequence[str], date: str | None = None) -> Release:
    """Compute the next version and its release notes from commit messages.

    The notes list every commit under its group, including commits that do not
    by themselves cause a bump.
    """
    version, level = next_version(base_version, messages)
    commits = [parse_commit(m) for m in messages]
    notes = render_release_notes(version, commits, date=date)
    return Release(version=version, bump=level, notes=notes)
