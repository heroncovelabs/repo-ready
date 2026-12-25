"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the
  ``subject``, the body and footers (including ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footers).  Messages that do not follow the convention
  are returned with ``conventional=False`` and never affect the version.
- :func:`bump_level` and :func:`next_version` compute the SemVer bump implied
  by a commit list.  Breaking changes bump MAJOR, ``feat`` bumps MINOR and
  ``fix``/``perf`` bump PATCH.  Pre-1.0 versions (``0.x.y``) follow the usual
  0.x convention: a breaking change bumps MINOR and a feature bumps PATCH, so
  MAJOR stays 0 until a deliberate move to ``1.0.0``.
- :func:`render_release_notes` produces Markdown grouped as breaking changes,
  features, fixes and other changes.  Output depends only on its inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "Release",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::\s| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """A commit message split into Conventional Commits parts."""

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    base_version: str
    bump: Optional[str]
    version: str
    notes: str


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits spec."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    first = lines[0].strip()
    rest = lines[1:]

    header = _HEADER_RE.match(first)
    if header is None:
        return ParsedCommit(raw=message, subject=first, conventional=False)

    # Body and footers are separated from the header and each other by blank
    # lines.  A paragraph whose first line looks like ``Token: value`` (or
    # ``Token #value``) is a footer paragraph; everything else is body.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in rest:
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
    for paragraph in paragraphs:
        if _FOOTER_RE.match(paragraph[0]):
            for line in paragraph:
                footer = _FOOTER_RE.match(line)
                if footer is not None:
                    footers.append((footer.group("token"), footer.group("value").strip()))
                elif footers:
                    # Continuation line of the previous footer value.
                    token, value = footers[-1]
                    footers[-1] = (token, f"{value}\n{line.strip()}")
        else:
            body_parts.append("\n".join(paragraph))

    breaking_footers = [
        value for token, value in footers if token.replace("-", " ") == "BREAKING CHANGE"
    ]
    breaking = header.group("bang") is not None or bool(breaking_footers)
    breaking_description: Optional[str] = None
    if breaking_footers:
        breaking_description = breaking_footers[0]
    elif breaking:
        breaking_description = header.group("subject").strip()

    scope = header.group("scope")
    if scope is not None:
        scope = scope.strip() or None

    return ParsedCommit(
        raw=message,
        subject=header.group("subject").strip(),
        conventional=True,
        type=header.group("type").lower(),
        scope=scope,
        breaking=breaking,
        breaking_description=breaking_description,
        body="\n\n".join(body_parts),
        footers=tuple(footers),
    )


def _coerce(commits: Iterable[ParsedCommit | str]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[ParsedCommit | str], base_version: str = "1.0.0") -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    ``base_version`` only matters for the pre-1.0 rules: when the base major
    is 0, a breaking change yields ``"minor"`` and a feature yields
    ``"patch"``.
    """
    major_base = _parse_version(base_version)[0]
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return "major" if major_base >= 1 else "minor"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "minor" if major_base >= 1 else "patch"
    if any(c.conventional and c.type in ("fix", "perf") for c in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next SemVer version for ``base_version`` and ``commits``.

    When no commit calls for a release the base version is returned unchanged.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_GROUPS = (
    ("Breaking changes", "breaking"),
    ("Features", "feat"),
    ("Fixes", "fix"),
    ("Other changes", "other"),
)


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ParsedCommit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    return f"- {text}"


def _sort_key(commit: ParsedCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.raw)


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    release_date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear in the order breaking changes, features, fixes, other
    changes; empty groups are omitted.  Entries inside a group are sorted by
    scope, subject and raw message so the output does not depend on input
    order.  Each breaking entry is followed by its breaking-change description.
    """
    _parse_version(version)
    parsed = _coerce(commits)
    heading = f"## {version}"
    if release_date:
        heading += f" - {release_date}"
    lines = [heading, ""]

    buckets: dict[str, list[ParsedCommit]] = {key: [] for _, key in _GROUPS}
    for commit in parsed:
        buckets[_group_of(commit)].append(commit)

    for title, key in _GROUPS:
        entries = sorted(buckets[key], key=_sort_key)
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in entries:
            lines.append(_entry(commit))
            if key == "breaking" and commit.breaking_description:
                lines.append(f"  - BREAKING: {commit.breaking_description}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str,
    messages: Sequence[str],
    release_date: Optional[str] = None,
) -> Release:
    """Compute the next version and its release notes from raw commit messages."""
    parsed = _coerce(messages)
    version = next_version(base_version, parsed)
    return Release(
        base_version=base_version,
        bump=bump_level(parsed, base_version),
        version=version,
        notes=render_release_notes(version, parsed, release_date),
    )
