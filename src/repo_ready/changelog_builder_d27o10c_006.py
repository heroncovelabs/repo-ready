"""Conventional Commits parsing and deterministic SemVer release building.

Public API:

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footers, subject and body).  Messages that do not follow
  the convention are returned with ``conventional=False`` instead of raising.
- :func:`determine_bump` returns the SemVer component (``"major"``,
  ``"minor"``, ``"patch"`` or ``"none"``) implied by a commit list.
- :func:`next_version` applies that bump to a base ``MAJOR.MINOR.PATCH``
  version.  While the major version is ``0`` a breaking change bumps the
  minor version instead of the major one (pre-1.0 rule).
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, bug fixes, other changes.
- :func:`build_release` combines the above into ``(next_version, markdown)``.

Rules used for bumps:

- breaking commit (``!`` or ``BREAKING CHANGE`` footer): major (minor while 0.x);
- ``feat``: minor;
- ``fix`` and ``perf``: patch;
- anything else (including non-conventional messages): no bump.

Output is a pure function of its input: commits keep their input order inside
each section and no dates or timestamps are emitted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "determine_bump",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_ORDER = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``description`` holds the subject line, ``breaking`` is ``False`` and
    ``conventional`` is ``False``.
    """

    raw: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    description: str = ""
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _normalize(message: str) -> str:
    return message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.  Raises ``ValueError`` for an empty message."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = _normalize(message)
    if not text.strip():
        raise ValueError("empty commit message")

    lines = text.split("\n")
    subject = lines[0].strip()
    header = _HEADER_RE.match(subject)
    if header is None:
        return ConventionalCommit(raw=message, conventional=False, description=subject)

    # Split the remainder into blank-line separated paragraphs.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines[1:]:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(current)

    body_parts: list[str] = []
    footers: list[tuple[str, str]] = []
    for para in paragraphs:
        m = _FOOTER_RE.match(para[0])
        if m is None:
            body_parts.append("\n".join(para))
            continue
        # A footer paragraph: continuation lines belong to the last value.
        token = m.group("token")
        value_lines = [m.group("value").strip()]
        for cont in para[1:]:
            value_lines.append(cont.strip())
        footers.append((token, "\n".join(value_lines).strip()))

    breaking_notes = tuple(value for token, value in footers if token in _BREAKING_TOKENS)
    breaking = header.group("breaking") == "!" or bool(breaking_notes)
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=header.group("type").lower(),
        scope=header.group("scope"),
        description=header.group("description").strip(),
        breaking=breaking,
        breaking_notes=breaking_notes,
        body="\n\n".join(body_parts),
        footers=tuple(footers),
    )


def parse_commits(messages: list[str] | tuple[str, ...]) -> list[ConventionalCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _VERSION_RE.match(version.strip())
    if m is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(m.group("major")), int(m.group("minor")), int(m.group("patch"))


def determine_bump(commits: list[ConventionalCommit]) -> str:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.

    This is the highest bump implied by the commits, before the pre-1.0 rule
    is applied (see :func:`next_version`).
    """
    level = "none"
    rank = {"none": 0, "patch": 1, "minor": 2, "major": 3}
    for c in commits:
        if not c.conventional:
            continue
        if c.breaking:
            candidate = "major"
        elif c.type == "feat":
            candidate = "minor"
        elif c.type in ("fix", "perf"):
            candidate = "patch"
        else:
            candidate = "none"
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: list[ConventionalCommit]) -> str:
    """Compute the next version from ``base_version`` and ``commits``.

    Returns the base version unchanged (without a ``v`` prefix) when no commit
    implies a release.  While the base major version is ``0``, a breaking
    change bumps the minor version and resets the patch version.
    """
    major, minor, patch = _parse_version(base_version)
    level = determine_bump(commits)
    if level == "major":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.description}"
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def render_release_notes(
    commits: list[ConventionalCommit], version: str | None = None
) -> str:
    """Render grouped Markdown release notes.

    Each commit appears once, in the first matching section: breaking changes,
    features, bug fixes, then other changes (also used for non-conventional
    messages).  Empty sections are omitted and commits keep their input order.
    """
    heading = f"## {version.strip().lstrip('v')}" if version else "## Unreleased"
    sections: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        sections[_section_for(commit)].append(_entry(commit))

    out = [heading, ""]
    if not any(sections.values()):
        out.append("No notable changes.")
        return "\n".join(out) + "\n"
    for name in _SECTION_ORDER:
        if not sections[name]:
            continue
        out.append(f"### {name}")
        out.append("")
        out.extend(sections[name])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def build_release(
    base_version: str, messages: list[str] | tuple[str, ...]
) -> tuple[str, str]:
    """Return ``(next_version, markdown_release_notes)`` for ``messages``."""
    commits = parse_commits(list(messages))
    version = next_version(base_version, commits)
    return version, render_release_notes(commits, version)
