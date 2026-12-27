"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
follow the convention are kept as non-conventional commits so they still
appear in the release notes.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf`` bump
  PATCH, and anything else leaves the version unchanged;
- before 1.0.0 the public API is unstable, so a breaking change bumps MINOR
  and every other release-worthy change bumps PATCH.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (breaking changes, features, fixes, other changes) and entries sorted
by scope and text, so the output does not depend on the input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the whole first line.  ``breaking_note`` holds the text of
    a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    scope = match.group("scope")
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    A footer value continues over following lines until a blank line or the
    next footer token.
    """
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
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the SemVer level (``major``/``minor``/``patch``) the commits
    require, ignoring pre-1.0 rules, or ``None`` if none is release-worthy."""
    best = -1
    for commit in _as_commits(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            best = max(best, 1)
        elif commit.type in _PATCH_TYPES:
            best = max(best, 0)
    return _LEVELS[best] if best >= 0 else None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``, optional
    leading ``v``) given ``commits``.

    The base is returned unchanged when no commit is release-worthy.  While
    MAJOR is 0, a breaking change bumps MINOR and features bump PATCH.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using their
    footer text when present.  Empty sections are omitted.
    """
    sections: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        if commit.breaking:
            section, text = "Breaking Changes", commit.breaking_note or commit.subject
        elif commit.type == "feat":
            section, text = "Features", commit.subject
        elif commit.type == "fix":
            section, text = "Bug Fixes", commit.subject
        else:
            section, text = "Other Changes", commit.subject
        sections[section].append((commit.scope or "", text, _entry(commit, text)))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for name in _SECTIONS:
        entries = sorted(sections[name])
        if entries:
            out += ["", f"### {name}", ""]
            out += [line for _, _, line in entries]
    if len(out) == 1:
        out += ["", "_No changes._"]
    return "\n".join(out) + "\n"
