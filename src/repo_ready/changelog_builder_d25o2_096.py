"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (either the ``!``
marker before the colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages that do not follow the convention are still returned, with
``conventional`` set to ``False`` and the first line used as the subject.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` commit bumps MINOR;
- a ``fix`` commit bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries inside a group
are sorted by scope and subject, so the output does not depend on the order
in which commits are supplied.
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
    r"(?:\((?P<scope>[^()\s](?:[^()]*[^()\s])?)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages.
    ``breaking_description`` holds the text of a ``BREAKING CHANGE`` footer,
    if one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    breaking_description = _breaking_footer(lines[1:])

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"],
        breaking=bool(match["bang"]) or breaking_description is not None,
        breaking_description=breaking_description,
        conventional=True,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["description"].strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  While
    the major version is ``0`` a breaking change bumps MINOR instead of MAJOR.
    Raises :class:`ValueError` if ``base_version`` is not a plain SemVer core.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))

    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the
    footer description when one is given.  Empty groups are omitted.
    """
    groups: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            key = "breaking"
            text = commit.breaking_description or commit.subject
        else:
            key = commit.type if commit.type in ("feat", "fix") else "other"
            text = commit.subject
        groups[key].append((commit.scope or "", text))

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    lines = [heading]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines += ["", f"### {title}", ""]
        for scope, text in sorted(groups[key]):
            lines.append(f"- **{scope}:** {text}" if scope else f"- {text}")
    return "\n".join(lines) + "\n"
