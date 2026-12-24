"""Build SemVer release notes and the next version from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns a commit message into a
:class:`ConventionalCommit`; messages that do not follow the Conventional
Commits header format (``type(scope)!: subject``) are kept as non-conventional
commits so they still appear under "Other Changes".

:func:`next_version` applies the SemVer bump implied by the commits:

- a breaking change (``!`` or a ``BREAKING CHANGE:`` footer) bumps major,
- a ``feat`` bumps minor,
- a ``fix`` bumps patch,
- anything else leaves the version unchanged.

Before 1.0.0 (``0.x.y``) a breaking change bumps minor instead of major, so
the public API is never declared stable implicitly.

:func:`render_release_notes` renders grouped Markdown with sections in
:data:`SECTIONS` order.  Entries inside a section are sorted by scope and
subject, so the output depends only on the set of commits, not their order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
#: Release-note sections, in render order.
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``conventional`` is ``False`` when the header does not follow the
    Conventional Commits format; ``type`` is then empty and ``subject`` holds
    the raw first line.  ``breaking_note`` is the ``BREAKING CHANGE`` footer
    text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type="", scope=None, subject=header, conventional=False)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body[index + 1 :]:
            follow = follow.strip()
            if not follow or _FOOTER_RE.match(follow):
                break
            parts.append(follow)
        return " ".join(parts)
    return None


def bump_kind(commits: Sequence[ConventionalCommit]) -> str | None:
    """Return the strongest SemVer bump the commits require, or ``None``."""
    if any(commit.breaking for commit in commits):
        return MAJOR
    if any(commit.type == "feat" for commit in commits):
        return MINOR
    if any(commit.type == "fix" for commit in commits):
        return PATCH
    return None


def next_version(base_version: str, commits: Sequence[ConventionalCommit]) -> str:
    """Return the version following ``base_version`` (``X.Y.Z``, optional ``v``).

    Raises :class:`ValueError` when ``base_version`` is not a plain SemVer
    core version.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    bump = bump_kind(commits)
    if bump == MAJOR and major == 0:
        bump = MINOR
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section == OTHER_SECTION:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    text = f"**{label}:** {commit.subject}" if label else commit.subject
    if commit.breaking_note:
        text = f"{text} — {commit.breaking_note}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.type, commit.subject.lower(), commit.subject)


def render_release_notes(version: str, commits: Sequence[ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty sections are omitted; a release without commits says so.
    """
    grouped: dict[str, list[ConventionalCommit]] = {section: [] for section in SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    out = [f"## {version}", ""]
    for section in SECTIONS:
        members = sorted(grouped[section], key=_sort_key)
        if not members:
            continue
        out.extend([f"### {section}", ""])
        out.extend(_entry(commit, section) for commit in members)
        out.append("")
    if len(out) == 2:
        out.extend(["No changes.", ""])
    return "\n".join(out)


def build_release(base_version: str, messages: Sequence[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
