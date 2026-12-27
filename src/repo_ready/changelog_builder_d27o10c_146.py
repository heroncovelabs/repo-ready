"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a `Conventional Commits
<https://www.conventionalcommits.org/en/v1.0.0/>`_ message into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose
header does not follow the convention are kept as non-conventional commits
so they can still be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- before ``1.0.0`` every bump shifts down one level (Cargo style): a breaking
  change bumps minor, while ``feat``, ``fix`` and ``perf`` bump patch;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped as breaking changes,
features, fixes and other changes.  Entries within a group are sorted by
scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")

_SECTION_TITLES = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("features", "Features"),
    ("fixes", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` when the header is not a Conventional Commit; in
    that case ``subject`` holds the first line of the message verbatim.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    footer = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_description=footer or None,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.  An empty value is returned as ``""``.
    """
    collected: list[str] | None = None
    for line in body_lines:
        if collected is None:
            found = _BREAKING_FOOTER_RE.match(line)
            if found:
                collected = [found.group("text").strip()]
            continue
        if not line.strip() or _FOOTER_TOKEN_RE.match(line):
            break
        collected.append(line.strip())
    if collected is None:
        return None
    return " ".join(part for part in collected if part)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(
    commits: Iterable[str | ConventionalCommit], base_version: str = "1.0.0"
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    Pre-1.0 base versions shift every bump down one level (see module docs).
    """
    major, _, _ = _parse_version(base_version)
    rank = -1
    for commit in _coerce(commits):
        if commit.breaking:
            rank = max(rank, 2)
        elif commit.type in _FEATURE_TYPES:
            rank = max(rank, 1)
        elif commit.type in _FIX_TYPES:
            rank = max(rank, 0)
    if rank < 0:
        return None
    if major == 0:
        rank = max(rank - 1, 0)
    return _LEVELS[rank]


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after *base_version*."""
    major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version {version!r}: expected MAJOR.MINOR.PATCH")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render grouped Markdown release notes for *version*.

    A breaking commit is listed only under breaking changes, described by
    its footer text when present and by its subject otherwise.
    """
    sections: dict[str, list[tuple[str, str, str]]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in _coerce(commits):
        if not commit.subject:
            continue
        if commit.breaking:
            key, text = "breaking", commit.breaking_description or commit.subject
        elif commit.type in _FEATURE_TYPES:
            key, text = "features", commit.subject
        elif commit.type in _FIX_TYPES:
            key, text = "fixes", commit.subject
        elif commit.type is not None:
            key, text = "other", f"{commit.type}: {commit.subject}"
        else:
            key, text = "other", commit.subject
        prefix = f"**{commit.scope}:** " if commit.scope else ""
        sections[key].append((commit.scope or "", text, f"- {prefix}{text}"))

    out = [f"## {version}", ""]
    for key, title in _SECTION_TITLES:
        entries = sorted(sections[key])
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(line for _, _, line in entries)
        out.append("")
    if len(out) == 2:
        out.extend(["No notable changes.", ""])
    return "\n".join(out)


def build_release(
    base_version: str, messages: Iterable[str | ConventionalCommit]
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for *messages*."""
    commits = _coerce(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
