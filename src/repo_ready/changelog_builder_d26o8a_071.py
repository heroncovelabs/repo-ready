"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, subject and breaking-change information (``!`` marker or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do not
follow the convention are still returned, flagged as non-conventional.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch;
- ``0.y.z``: everything shifts down one level, because the minor component acts
  as the major one before 1.0: breaking -> minor, ``feat``/``fix``/``perf`` ->
  patch.

Other types (``docs``, ``chore`` ...) and non-conventional commits do not
trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces grouped Markdown ordered as breaking
changes, features, bug fixes and other changes.  Entries inside each group
are sorted by scope then subject, so the output does not depend on the order
the commits were supplied in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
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
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None`` and
    ``subject`` holds the first line of the message verbatim.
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
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    scope = match.group("scope").strip() if match and match.group("scope") is not None else None
    if match is None or scope == "":
        return ConventionalCommit(type=None, scope=None, subject=header)

    subject = match.group("subject")
    footer = _breaking_footer(lines[1:])
    breaking = bool(match.group("bang")) or footer is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=subject,
        breaking=breaking,
        breaking_description=(footer or subject) if breaking else None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part) or None
    return None


def bump_level(commits: Iterable[ConventionalCommit], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits."""
    rank = -1
    for commit in commits:
        if commit.breaking:
            rank = max(rank, 2)
        elif commit.type == "feat":
            rank = max(rank, 1)
        elif commit.type in _PATCH_TYPES:
            rank = max(rank, 0)
    if rank < 0:
        return None
    if pre_1_0:
        rank = max(rank - 1, 0)
    return _LEVELS[rank]


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``, which is dropped from the result.
    Commits may be given as raw messages or already parsed.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    parsed = [_ensure_parsed(commit) for commit in commits]
    level = bump_level(parsed, pre_1_0=major == 0)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit | str],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section: breaking commits under
    "Breaking Changes" (using the footer text when present), then ``feat``
    under "Features", ``fix`` under "Bug Fixes" and everything else, including
    non-conventional commits, under "Other Changes".  Empty sections are
    omitted.
    """
    keyed: dict[str, list[tuple[str, str, str]]] = {title: [] for title in _SECTIONS}
    for commit in (_ensure_parsed(c) for c in commits):
        if commit.breaking:
            title, text = "Breaking Changes", commit.breaking_description or commit.subject
        elif commit.type == "feat":
            title, text = "Features", commit.subject
        elif commit.type == "fix":
            title, text = "Bug Fixes", commit.subject
        else:
            title, text = "Other Changes", commit.subject
        scope = commit.scope or ""
        entry = f"- **{scope}:** {text}" if scope else f"- {text}"
        keyed[title].append((scope, text, entry))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for title in _SECTIONS:
        entries = sorted(keyed[title])
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        out.extend(entry for _, _, entry in entries)
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _ensure_parsed(commit: ConventionalCommit | str) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
