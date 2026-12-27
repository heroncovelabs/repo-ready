"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` turns a raw commit message into a :class:`Commit` following
the `Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_
header grammar ``type(scope)!: subject``.  Footers are read from the trailing
paragraphs of the message; a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer marks the commit as breaking and its text becomes the breaking note.
Messages whose header does not follow the grammar are kept as
non-conventional commits so they still show up in the release notes.

``bump_level`` and ``next_version`` derive the next version from a base
``MAJOR.MINOR.PATCH`` version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.y.z``: every level shifts down one place (breaking -> minor,
  ``feat``/``fix`` -> patch), so a pre-1.0 project never reaches ``1.0.0``
  implicitly.

Any other commit type, and non-conventional commits, do not bump the version.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Within a group, entries keep the order in which commits were given, so the
output depends only on the input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional commits ``conventional`` is ``False``, ``type`` is
    empty and ``subject`` holds the first line of the message.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None or not match["subject"].strip() or (
        match["scope"] is not None and not match["scope"].strip()
    ):
        body = "\n".join(lines[1:]).strip()
        return Commit(type="", scope=None, subject=header, body=body, conventional=False)

    body_lines, footers = _split_footers(lines[1:])
    notes = tuple(value for token, value in footers if token in _BREAKING_TOKENS)
    scope = match["scope"].strip() if match["scope"] is not None else None
    return Commit(
        type=match["type"].lower(),
        scope=scope,
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or bool(notes),
        breaking_notes=notes,
        body="\n".join(body_lines).strip(),
    )


def _split_footers(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    The footer section is the longest run of trailing paragraphs that each
    start with a footer token.  Inside it, a line that does not start with a
    token continues the value of the previous footer.
    """
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    split = len(paragraphs)
    while split > 0 and _FOOTER_RE.match(paragraphs[split - 1][0]):
        split -= 1

    footers: list[tuple[str, str]] = []
    for paragraph in paragraphs[split:]:
        for line in paragraph:
            footer = _FOOTER_RE.match(line)
            if footer:
                footers.append((footer["token"], footer["value"].strip()))
            else:
                token, value = footers[-1]
                footers[-1] = (token, f"{value} {line.strip()}".strip())

    body = "\n\n".join("\n".join(paragraph) for paragraph in paragraphs[:split])
    return body.splitlines(), footers


def bump_level(base_version: str, commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no bump."""
    major, _, _ = _parse_version(base_version)
    commits = list(commits)
    if any(commit.breaking for commit in commits):
        level = _MAJOR
    elif any(commit.type == "feat" for commit in commits):
        level = _MINOR
    elif any(commit.type == "fix" for commit in commits):
        level = _PATCH
    else:
        return None
    if major == 0:
        return _MINOR if level == _MAJOR else _PATCH
    return level


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` given ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(base_version, commits)
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            notes = commit.breaking_notes or (commit.subject,)
            breaking.extend(_entry(commit.scope, note) for note in notes)
        elif commit.type == "feat":
            features.append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit.scope, commit.subject))
        elif commit.conventional:
            prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            other.append(f"- {prefix}: {commit.subject}")
        else:
            other.append(f"- {commit.subject}")

    out = [f"## {version}", ""]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, entries in sections:
        if entries:
            out.extend([f"### {title}", "", *entries, ""])
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def _entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"
