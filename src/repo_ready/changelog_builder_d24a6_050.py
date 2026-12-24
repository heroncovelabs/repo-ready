"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` reads a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ format::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages that do not match are still returned, flagged as non-conventional,
so they can be listed under "Other Changes" instead of being dropped.

``next_version`` bumps a ``MAJOR.MINOR.PATCH`` base version from a list of
commits.  From ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps
MINOR and a ``fix`` bumps PATCH.  Before ``1.0.0`` the public API is not yet
stable, so every bump shifts down one level: a breaking change bumps MINOR
and ``feat``/``fix`` bump PATCH.  Other commit types do not trigger a release
and leave the version unchanged.

``render_release_notes`` produces Markdown grouped, in order, into Breaking
Changes, Features, Bug Fixes and Other Changes.  Entries inside each group are
sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ConventionalCommit",
    "build_release_notes",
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
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` is ``""``, ``conventional`` is
    ``False`` and ``subject`` holds the first line of the message verbatim.
    """

    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    conventional: bool


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )

    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> Optional[str]:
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
        return " ".join(part for part in parts if part) or None
    return None


def _coerce(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base_version`` is not a plain SemVer triple.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    parsed = [c for c in _coerce(commits) if c.conventional]
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.type == "fix" for c in parsed):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _label(commit: ConventionalCommit, section: str) -> str:
    if section == "Other Changes":
        if not commit.conventional:
            return ""
        return f"{commit.type}({commit.scope})" if commit.scope else commit.type
    return commit.scope or ""


def _entry(commit: ConventionalCommit, section: str) -> str:
    label = _label(commit, section)
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_description and commit.breaking_description != commit.subject:
        entry += f"\n  - {commit.breaking_description}"
    return entry


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; if every group is empty a placeholder line is
    emitted.  The result always ends with a single newline.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTIONS}
    for commit in _coerce(commits):
        section = _section(commit)
        entry = _entry(commit, section)
        grouped[section].append((_label(commit, section), commit.subject, entry))

    lines = [f"## {version} ({date})" if date else f"## {version}"]
    for name in _SECTIONS:
        entries = sorted(grouped[name])
        if not entries:
            continue
        lines += ["", f"### {name}", ""]
        lines += [entry for _, _, entry in entries]
    if len(lines) == 1:
        lines += ["", "_No notable changes._"]
    return "\n".join(lines) + "\n"


def build_release_notes(
    base_version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Compute the next version from ``commits`` and render its release notes."""
    parsed = _coerce(commits)
    return render_release_notes(next_version(base_version, parsed), parsed, date)
