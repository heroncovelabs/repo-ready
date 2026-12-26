"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`,
recognising the `Conventional Commits <https://www.conventionalcommits.org/>`_
header ``type(scope)!: subject`` and ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footers.  Messages that do not follow the convention are
kept as non-conventional commits instead of being rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``, because
  pre-1.0 releases signal incompatible changes with the minor component);
- a ``feat`` commit bumps MINOR;
- a ``fix`` or ``perf`` commit bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped, in this fixed order, into
Breaking Changes, Features, Bug Fixes and Other Changes.  Entries keep the
order of the input commits, so equal input always yields identical output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_changelog",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that do not follow the convention; in
    that case ``subject`` is the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    subject = match.group("subject").strip()
    footer_text = _breaking_footer(lines[1:])
    breaking = match.group("bang") is not None or footer_text is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=subject,
        breaking=breaking,
        breaking_description=(footer_text or subject) if breaking else None,
    )


def _breaking_footer(body_lines: Sequence[str]) -> str | None:
    """Return the text of the first BREAKING CHANGE footer, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            stripped = continuation.strip()
            if not stripped or _FOOTER_TOKEN_RE.match(stripped):
                break
            parts.append(stripped)
        return " ".join(part for part in parts if part)
    return None


def determine_bump(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    The result ignores the 0.x rule; :func:`next_version` applies it.
    """
    bump: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if bump is None or _BUMP_RANK[candidate] > _BUMP_RANK[bump]:
            bump = candidate
    return bump


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after *base_version*.

    A leading ``v`` on *base_version* is accepted and dropped from the
    result.  The base version is returned unchanged when no commit warrants
    a release.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    bump = determine_bump(commits)
    if bump == "major" and major == 0:
        bump = "minor"

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(text: str, scope: str | None) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    release_date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under Breaking Changes, using their
    footer description when present.  Non-conventional commits and
    conventional types other than ``feat``/``fix`` go under Other Changes.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            breaking.append(_entry(commit.breaking_description or commit.subject, commit.scope))
        elif commit.type == "feat":
            features.append(_entry(commit.subject, commit.scope))
        elif commit.type == "fix":
            fixes.append(_entry(commit.subject, commit.scope))
        elif commit.type is None:
            other.append(_entry(commit.subject, None))
        else:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            other.append(_entry(commit.subject, label))

    heading = f"## {version}" + (f" ({release_date})" if release_date else "")
    blocks = [heading]
    for title, entries in (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_changelog(
    base_version: str,
    messages: Iterable[str],
    release_date: str | None = None,
) -> tuple[str, str]:
    """Parse *messages* and return ``(next_version, release_notes_markdown)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, release_date)
