"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` turns one commit message into a :class:`Commit`:

- ``type`` (lower-cased), optional ``scope``, the ``!`` breaking marker and
  the ``subject`` of a ``type(scope)!: subject`` header;
- ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers, which mark the commit
  as breaking and whose text is kept in ``breaking_notes``.

Messages whose first line does not match the header grammar are kept with
``conventional=False``.  They never bump the version and are listed under
"Other Changes" in the release notes.

``next_version`` computes the next version from a base ``MAJOR.MINOR.PATCH``
and a commit list:

- ``major >= 1``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``major == 0`` (pre-1.0): breaking -> minor (patch reset to 0), ``feat``
  and ``fix`` -> patch;
- any other commit type, or a non-conventional message, does not bump.

``render_release_notes`` produces Keep-a-Changelog style Markdown with the
sections "Breaking Changes", "Features", "Fixes" and "Other Changes" in that
order.  Empty sections are omitted and entries are sorted, so the output
depends only on the set of commits, not on their order.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass, field

__all__ = [
    "Commit",
    "ReleaseNotes",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE): ?(?P<value>.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)
_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``subject`` are ``None`` for non-conventional messages, and
    ``summary`` holds the first line of the raw message in that case.
    """

    raw: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    subject: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)
    body: str = ""

    @property
    def summary(self) -> str:
        if self.conventional and self.subject is not None:
            return self.subject
        return self.raw.split("\n", 1)[0].strip()


@dataclass(frozen=True)
class ReleaseNotes:
    """Result of :func:`build_release`: the new version and its Markdown."""

    version: str
    bump: str
    markdown: str


def parse_version(text: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(text.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
    return (int(match["major"]), int(match["minor"]), int(match["patch"]))


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(raw=message, conventional=False, body=body)

    footers = _breaking_footers(rest)
    return Commit(
        raw=message,
        conventional=True,
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"].strip(),
        breaking=bool(match["breaking"]) or bool(footers),
        breaking_notes=tuple(note for note in footers if note),
        body=body,
    )


def _breaking_footers(lines: list[str]) -> list[str]:
    """Return the text of every ``BREAKING CHANGE:`` footer in ``lines``.

    One entry per footer, possibly empty.  A footer's value continues over
    the following non-blank lines.
    """
    notes: list[str] = []
    collecting = False
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            notes.append(footer["value"].strip())
            collecting = True
        elif not line.strip():
            collecting = False
        elif collecting:
            notes[-1] = f"{notes[-1]} {line.strip()}".strip()
    return notes


def determine_bump(base: tuple[int, int, int], commits: list[Commit] | tuple[Commit, ...]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no bump)."""
    pre_1_0 = base[0] == 0
    best: str | None = None
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            level = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            level = "patch" if pre_1_0 else "minor"
        elif commit.type == "fix":
            level = "patch"
        else:
            continue
        if best is None or _BUMP_ORDER[level] > _BUMP_ORDER[best]:
            best = level
    return best


def next_version(base_version: str, commits: list[Commit] | tuple[Commit, ...]) -> str | None:
    """Return the next version string, or ``None`` when nothing is releasable."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump((major, minor, patch), commits)
    if bump is None:
        return None
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major}.{minor + 1}.0"
    if major == 0:
        return f"0.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str,
    commits: list[Commit] | tuple[Commit, ...],
    *,
    release_date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    heading = f"## [{version}]"
    if release_date is not None:
        heading += f" - {release_date}"
    lines = [heading, ""]

    groups: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_key(commit)].append(commit)

    for key, title in _SECTIONS:
        entries = groups[key]
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for line in sorted(_entry(c, key) for c in entries):
            lines.append(line)
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _section_key(commit: Commit) -> str:
    if commit.conventional and commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.summary}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {prefix}{commit.subject}"
    if section == "breaking" and commit.breaking_notes:
        line += "".join(f"\n  - {note}" for note in commit.breaking_notes)
    return line


def build_release(
    base_version: str,
    commits: list[Commit] | tuple[Commit, ...],
    *,
    release_date: str | None = None,
) -> ReleaseNotes:
    """Compute the next version and its release notes.

    Raises ``ValueError`` when no commit warrants a release.  ``release_date``
    must be an ISO ``YYYY-MM-DD`` date when given; it is written into the
    heading and is otherwise omitted so the output stays deterministic.
    """
    base = parse_version(base_version)
    bump = determine_bump(base, commits)
    version = next_version(base_version, commits)
    if bump is None or version is None:
        raise ValueError("no releasable commits since " + base_version)
    if release_date is not None:
        _datetime.date.fromisoformat(release_date)
    markdown = render_release_notes(version, commits, release_date=release_date)
    return ReleaseNotes(version=version, bump=bump, markdown=markdown)
