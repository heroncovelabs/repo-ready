"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not follow the ``type(scope)!: subject`` shape are kept as
non-conventional commits rather than rejected.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- from ``1.0.0`` on, a breaking change bumps the major version, a ``feat``
  bumps the minor version and a ``fix`` bumps the patch version;
- before ``1.0.0`` (``0.y.z``) the public API is not considered stable, so a
  breaking change or a ``feat`` bumps the minor version and a ``fix`` bumps
  the patch version;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, and the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into *Breaking Changes*,
*Features*, *Bug Fixes* and *Other Changes*, in that order.  Every commit is
listed exactly once and entries are sorted within each group, so the output
does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Commit",
    "build_release",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional messages ``conventional`` is ``False``, ``type`` and
    ``scope`` are ``None`` and ``subject`` holds the first message line.
    ``breaking_description`` is the text of the ``BREAKING CHANGE`` footer,
    or ``None`` when the commit has no such footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a single commit ``message`` into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    subject = match.group("subject").strip() if match else ""
    scope = match.group("scope").strip() if match and match.group("scope") else None
    if not match or not subject or (match.group("scope") is not None and not scope):
        return Commit(type=None, scope=None, subject=header, conventional=False)

    description = _breaking_footer(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope,
        subject=subject,
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text found in ``body``, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"invalid base version {version!r}: expected MAJOR.MINOR.PATCH")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_kind(base_version: str, commits: Iterable[Commit | str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    The result already accounts for the pre-1.0 rules, so a breaking change
    on a ``0.y.z`` base yields ``"minor"``.
    """
    major, _, _ = _parse_version(base_version)
    bump: str | None = None
    for commit in _coerce(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major" if major > 0 else "minor"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if _BUMP_RANK[candidate] > _BUMP_RANK[bump]:
            bump = candidate
    return bump


def next_version(base_version: str, commits: Iterable[Commit | str]) -> str:
    """Return the version that follows ``base_version`` given ``commits``."""
    major, minor, patch = _parse_version(base_version)
    bump = bump_kind(base_version, commits)
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if section == "other":
        text += f" ({commit.type})"
    entry = f"- {text}"
    if commit.breaking_description:
        entry += f"\n  - BREAKING CHANGE: {commit.breaking_description}"
    return entry


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        grouped[_section(commit)].append(commit)

    blocks = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            entries = [_entry(c, key) for c in sorted(grouped[key], key=_sort_key)]
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> dict[str, Any]:
    """Parse ``messages`` and return the bump, next version and release notes."""
    commits = _coerce(messages)
    version = next_version(base_version, commits)
    return {
        "bump": bump_kind(base_version, commits),
        "version": version,
        "notes": render_release_notes(version, commits),
    }
