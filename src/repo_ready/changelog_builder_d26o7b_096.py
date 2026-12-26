"""Conventional Commits parsing and deterministic SemVer changelog building.

``parse_commit`` splits a commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, subject and footers).  Messages
that do not follow the convention are still accepted: they are reported with
``conventional=False`` and fall into the "other changes" group.

``next_bump`` / ``next_version`` derive the next SemVer version from a base
version and a list of commit messages.  The rules are:

- a breaking change bumps ``major``;
- a ``feat`` bumps ``minor``;
- a ``fix`` or ``perf`` bumps ``patch``;
- anything else does not release.

Pre-1.0 (``0.x``) rules: a breaking change bumps ``minor`` (``0.x.y`` ->
``0.(x+1).0``) and features/fixes bump ``patch``, because a ``0.x`` API is not
yet stable.

``render_release_notes`` produces Markdown with sections in the fixed order
breaking changes, features, fixes, other changes.  Each commit appears in
exactly one section, in input order, so output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]*| #[ \t]*)(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of a single commit message."""

    raw: str
    subject: str
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    footers: tuple = field(default_factory=tuple)
    conventional: bool = False


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Non-conventional messages yield ``conventional=False``, ``type=None`` and
    the first line as ``subject``; they are never breaking.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    first = lines[0].strip()
    match = _HEADER_RE.match(first)
    if match is None:
        return ConventionalCommit(raw=message, subject=first)

    body_lines: list[str] = []
    footers: list[tuple[str, str]] = []
    # A footer block starts at a footer-looking line preceded by a blank line
    # (or directly after the header). Once started, footer-looking lines add
    # footers and other non-blank lines continue the previous footer.
    in_footers = False
    previous_blank = False
    for line in lines[1:]:
        footer = _FOOTER_RE.match(line)
        if footer and (in_footers or previous_blank):
            in_footers = True
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif in_footers and line.strip():
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        else:
            in_footers = False
            body_lines.append(line)
        previous_blank = not line.strip()
    body = "\n".join(body_lines).strip("\n")

    breaking_descriptions = [value for token, value in footers if _BREAKING_TOKEN_RE.match(token)]
    breaking = bool(match.group("breaking")) or bool(breaking_descriptions)
    description = breaking_descriptions[0] if breaking_descriptions else None
    scope = match.group("scope") or None

    return ConventionalCommit(
        raw=message,
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        breaking_description=description,
        body=body,
        footers=tuple(footers),
        conventional=True,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a plain ``[v]MAJOR.MINOR.PATCH``."""
    match = _SEMVER_RE.match(version.strip() if isinstance(version, str) else "")
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_bump(commits: Iterable[object], base_major: int = 1) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    ``commits`` may hold raw messages or :class:`ConventionalCommit` objects.
    ``base_major`` selects the pre-1.0 rules when it is ``0``.
    """
    levels = []
    for commit in commits:
        parsed = commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        if not parsed.conventional:
            continue
        if parsed.breaking:
            levels.append("major")
        elif parsed.type == "feat":
            levels.append("minor")
        elif parsed.type in ("fix", "perf"):
            levels.append("patch")
    if not levels:
        return None
    if "major" in levels:
        return "minor" if base_major == 0 else "major"
    if "minor" in levels:
        return "patch" if base_major == 0 else "minor"
    return "patch"


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next version after ``base`` for ``commits``.

    When no commit is releasable the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base)
    commits = list(commits)
    bump = next_bump(commits, base_major=major)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {prefix}{commit.subject}"
    if commit.breaking_description and commit.breaking_description != commit.subject:
        line += f" ({commit.breaking_description})"
    return line


def render_release_notes(
    version: str,
    commits: Sequence[object],
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections (empty ones are omitted): Breaking Changes, Features, Bug Fixes,
    Other Changes.  Non-conventional commits and non-releasable types such as
    ``docs`` or ``chore`` go under Other Changes.
    """
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in parsed:
        if commit.breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type in ("fix", "perf"):
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(commit))

    heading = f"## [{version.strip()}]"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(groups[key])
        out.append("")
    if not any(groups.values()):
        out.append("_No notable changes._")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
