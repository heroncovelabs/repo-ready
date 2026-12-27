"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, subject and footers).  Messages
that do not follow the convention are still accepted: they parse with
``conventional=False`` and are grouped under "Other Changes".

``determine_bump`` and ``next_version`` compute the next SemVer version from a
base version and a commit list:

- any breaking change -> major bump (``minor`` bump while the major version is
  0, the pre-1.0 rule);
- otherwise any ``feat`` -> minor bump (still ``minor`` while major is 0);
- otherwise any ``fix`` or ``perf`` -> patch bump;
- otherwise no bump (the base version is returned unchanged).

``render_release_notes`` produces grouped Markdown with sections in the fixed
order: Breaking Changes, Features, Bug Fixes, Other Changes.  Entries inside a
section are sorted, so the output does not depend on the input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": +(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?:: ?| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

_SECTION_ORDER = ("breaking", "feat", "fix", "other")
_SECTION_TITLES = {
    "breaking": "Breaking Changes",
    "feat": "Features",
    "fix": "Bug Fixes",
    "other": "Other Changes",
}


@dataclass(frozen=True)
class ConventionalCommit:
    """Parsed view of one commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages; ``type``
    is lower-cased otherwise.  ``breaking_description`` holds the text of the
    ``BREAKING CHANGE`` footer when present.
    """

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    body: str = ""
    footers: tuple = field(default_factory=tuple)
    breaking_description: Optional[str] = None


def _split_footers(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    Footers start at the first paragraph (after a blank line) whose first line
    matches the footer syntax; any later non-footer lines continue the
    previous footer value.
    """
    # Locate the start of the footer block: the last paragraph whose first
    # line looks like a footer, provided it is preceded by a blank line.
    starts = [i for i, ln in enumerate(lines) if _FOOTER_RE.match(ln)]
    footer_start = None
    for i in starts:
        if i == 0 or lines[i - 1].strip() == "":
            footer_start = i
            break
    if footer_start is None:
        return list(lines), []

    body_lines = list(lines[:footer_start])
    while body_lines and body_lines[-1].strip() == "":
        body_lines.pop()

    footers: list[tuple[str, str]] = []
    for ln in lines[footer_start:]:
        match = _FOOTER_RE.match(ln)
        if match:
            footers.append((match.group("token"), match.group("value").strip()))
        elif ln.strip() == "":
            continue
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + ln.strip()).strip())
        else:  # pragma: no cover - guarded by footer_start detection
            body_lines.append(ln)
    return body_lines, footers


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        body_lines, footers = _split_footers(rest)
        return ConventionalCommit(
            raw=message,
            subject=header,
            conventional=False,
            body="\n".join(body_lines).strip(),
            footers=tuple(footers),
            breaking=False,
        )

    body_lines, footers = _split_footers(rest)
    breaking_description = None
    breaking = bool(match.group("breaking"))
    for token, value in footers:
        if token in _BREAKING_TOKENS:
            breaking = True
            if breaking_description is None:
                breaking_description = value
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        body="\n".join(body_lines).strip(),
        footers=tuple(footers),
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return (int(match["major"]), int(match["minor"]), int(match["patch"]))


def _as_commits(commits: Iterable[object]) -> list[ConventionalCommit]:
    parsed: list[ConventionalCommit] = []
    for item in commits:
        if isinstance(item, ConventionalCommit):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_commit(item))
        else:
            raise TypeError(f"expected commit message str or ConventionalCommit, got {type(item).__name__}")
    return parsed


def determine_bump(commits: Iterable[object], base_version: str) -> str:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.

    Pre-1.0 rule (base major is 0): breaking changes bump ``minor`` rather than
    ``major``, and features bump ``minor`` as usual.
    """
    parse_version(base_version)  # validates the base version
    parsed = _as_commits(commits)
    major_zero = parse_version(base_version)[0] == 0

    if any(c.breaking for c in parsed):
        return "minor" if major_zero else "major"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "minor"
    if any(c.conventional and c.type in ("fix", "perf") for c in parsed):
        return "patch"
    return "none"


def next_version(base_version: str, commits: Iterable[object]) -> str:
    """Return the next SemVer version for ``base_version`` and ``commits``."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(commits, base_version)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry_text(commit: ConventionalCommit, section: str) -> str:
    if section == "breaking":
        text = commit.breaking_description or commit.subject
    else:
        text = commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    commits: Iterable[object],
    version: Optional[str] = None,
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes.

    Sections appear in the order Breaking Changes, Features, Bug Fixes, Other
    Changes; empty sections are omitted.  Entries within a section are sorted
    by their rendered text, so the result is independent of input order.
    """
    parsed = _as_commits(commits)
    grouped: dict[str, list[str]] = {key: [] for key in _SECTION_ORDER}
    for commit in parsed:
        section = _section_for(commit)
        grouped[section].append(_entry_text(commit, section))

    lines: list[str] = []
    if version is not None:
        heading = f"## {version.strip()}"
        if date:
            heading += f" - {date}"
        lines.append(heading)
    for key in _SECTION_ORDER:
        entries = sorted(set(grouped[key]))
        if not entries:
            continue
        if lines:
            lines.append("")
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(entries)
    return "\n".join(lines) + "\n" if lines else ""


def build_changelog(
    base_version: str,
    commits: Iterable[object],
    date: Optional[str] = None,
) -> tuple[str, str]:
    """Return ``(next_version, markdown_release_notes)`` for the commits."""
    commit_list = _as_commits(commits)
    version = next_version(base_version, commit_list)
    return version, render_release_notes(commit_list, version=version, date=date)
