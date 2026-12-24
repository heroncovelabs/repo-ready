"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: the
type, an optional scope, the ``!`` breaking marker, the subject, and a
``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.  Messages whose header
does not follow the ``type(scope)!: subject`` shape are kept as
non-conventional commits rather than rejected.

``next_version`` derives the next release from a base version:

- from ``1.0.0`` on, a breaking change bumps MAJOR, ``feat`` bumps MINOR and
  ``fix``/``perf`` bump PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not yet stable, so every
  bump is shifted down one level: a breaking change bumps MINOR and
  ``feat``/``fix``/``perf`` bump PATCH;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into breaking changes,
features, fixes and other changes, in that order.  Entries inside a section
are sorted, so the output does not depend on the order of the commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For a non-conventional commit ``type`` is ``None``, ``conventional`` is
    ``False`` and ``subject`` holds the first line of the message verbatim.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.
    """
    major, minor, patch = _parse_version(base_version)
    level = max((_bump_level(commit) for commit in commits), default=0)
    if major == 0 and level > _PATCH:
        level -= 1

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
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
    if section == "other":
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if section == "breaking" and commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes"; empty
    sections are omitted.
    """
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    blocks = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(sorted(grouped[key])))
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
