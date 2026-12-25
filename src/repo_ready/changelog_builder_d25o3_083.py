"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope,
breaking ``!`` marker, subject and an optional ``BREAKING CHANGE`` (or
``BREAKING-CHANGE``) footer.  Messages whose header does not follow the
convention are kept as non-conventional commits instead of being rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR (PATCH while the base is ``0.x``);
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Fixes and Other Changes (in that order).  Entries inside a group
are sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?:: | #)(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTION_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` is empty, ``scope`` is ``None``
    and ``subject`` holds the whole first line.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        bump = "major"
    elif any(c.type == "feat" for c in parsed):
        bump = "minor"
    elif any(c.type in _PATCH_TYPES for c in parsed):
        bump = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        # Pre-1.0: shift every bump one level down (breaking -> minor, feat -> patch).
        bump = {"major": "minor", "minor": "patch", "patch": "patch"}[bump]

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit, text: str) -> tuple[str, str, str]:
    return (commit.scope or "", text.casefold(), text)


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using their
    footer text when present and their subject otherwise.  Empty groups are
    omitted.
    """
    groups: dict[str, list[tuple[ConventionalCommit, str]]] = {
        title: [] for title in _SECTION_TITLES
    }
    for commit in _as_commits(commits):
        if commit.breaking:
            groups["Breaking Changes"].append((commit, commit.breaking_note or commit.subject))
        elif commit.type == "feat":
            groups["Features"].append((commit, commit.subject))
        elif commit.type == "fix":
            groups["Fixes"].append((commit, commit.subject))
        elif commit.subject:
            groups["Other Changes"].append((commit, commit.subject))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for title in _SECTION_TITLES:
        entries = sorted(groups[title], key=lambda item: _sort_key(*item))
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        out.extend(_entry(commit, text) for commit, text in entries)
    return "\n".join(out) + "\n"
