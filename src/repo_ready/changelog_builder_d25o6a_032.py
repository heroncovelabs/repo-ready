"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits <https://www.conventionalcommits.org/>`_
header grammar ``type(scope)!: subject`` plus the ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer.  Messages that do not match the grammar are kept
as non-conventional commits so nothing is silently dropped.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces grouped Markdown whose output depends only
on the version and the set of commits: sections appear in the fixed order
Breaking Changes, Features, Bug Fixes, Other Changes, and entries within a
section are sorted by scope and subject.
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
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVEL_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional messages, in
    which case ``subject`` holds the first line of the message verbatim.
    ``breaking_description`` is the ``BREAKING CHANGE`` footer text when one
    is present, otherwise ``None``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    The footer value continues over following lines until a blank line or
    the next footer token; continuation lines are joined with spaces.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("text").strip()]
        for follow in lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(type=None, scope=None, subject=header)

    footer = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_description=footer or None,
    )


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the SemVer level implied by the commits, before any ``0.x``
    adjustment.
    """
    level: str | None = None
    for commit in _as_commits(commits):
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if level is None or _LEVEL_RANK[candidate] > _LEVEL_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` given ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the ``v``.  While ``MAJOR`` is ``0`` a breaking
    change bumps MINOR instead of MAJOR.  Raises :class:`ValueError` for an
    invalid base version.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str, *, show_type: bool) -> str:
    if not commit.conventional:
        return f"- {text}"
    if show_type:
        prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"- {prefix}: {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.type or "", commit.subject)


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the footer
    text when available.  Empty sections are omitted; a release without
    commits renders a ``_No changes._`` placeholder.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in sorted(_as_commits(commits), key=_sort_key):
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            breaking.append(_entry(commit, text, show_type=False))
        elif commit.type == "feat":
            features.append(_entry(commit, commit.subject, show_type=False))
        elif commit.type == "fix":
            fixes.append(_entry(commit, commit.subject, show_type=False))
        else:
            other.append(_entry(commit, commit.subject, show_type=True))

    heading = f"## {version} - {date}" if date else f"## {version}"
    out = [heading, ""]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    rendered_any = False
    for title, entries in sections:
        if entries:
            out.extend([f"### {title}", "", *entries, ""])
            rendered_any = True
    if not rendered_any:
        out.extend(["_No changes._", ""])
    return "\n".join(out)
