"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (either the ``!``
marker in the header or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages that do not follow the convention are still accepted and
reported with ``conventional=False``.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- any breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix``
  bumps PATCH; other commits do not trigger a release, so the base version is
  returned unchanged;
- before 1.0.0 the public API is not considered stable, so a breaking change
  bumps MINOR instead of MAJOR (``0.4.2`` -> ``0.5.0``).

``render_release_notes`` produces Markdown release notes grouped into
Breaking Changes, Features, Fixes and Other Changes (in that order).  Entries
within a section are sorted by scope and subject, so the output does not
depend on the order in which commits are supplied.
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
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*(?:: | #)|BREAKING CHANGE: )")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")
_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message; raise ``ValueError`` if it is blank."""
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message is empty")
    body = "\n".join(lines[1:]).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    scope = match.group("scope")
    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first BREAKING CHANGE footer, if any.

    A footer value continues over following lines until the next footer token
    or a blank line; continuation lines are joined with single spaces.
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


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits."""
    level: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if level is None or _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    ``ValueError`` for anything other than a plain three-part version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, label: str | None, text: str) -> tuple[str, str, str]:
    prefix = f"**{label}:** " if label else ""
    return (commit.scope or "", text, f"- {prefix}{text}")


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the footer
    description when present.  Non-conventional commits go to Other Changes.
    """
    sections: dict[str, list[tuple[str, str, str]]] = {title: [] for title in _SECTION_TITLES}
    for commit in _coerce(commits):
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            sections["Breaking Changes"].append(_entry(commit, commit.scope, text))
        elif commit.type == "feat":
            sections["Features"].append(_entry(commit, commit.scope, commit.subject))
        elif commit.type == "fix":
            sections["Fixes"].append(_entry(commit, commit.scope, commit.subject))
        else:
            label = commit.type
            if label is not None and commit.scope:
                label = f"{label}({commit.scope})"
            sections["Other Changes"].append(_entry(commit, label, commit.subject))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading, ""]
    for title in _SECTION_TITLES:
        entries = sections[title]
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(line for _, _, line in sorted(entries))
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out).rstrip("\n") + "\n"
