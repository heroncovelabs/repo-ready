"""Conventional Commits parsing and deterministic SemVer release builder.

``parse_commit`` splits a commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, subject, body and footers).
Messages that do not follow the convention are returned with
``conventional=False`` and never influence the version.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version
and a list of commit messages:

- a breaking change (``type!:`` or a ``BREAKING CHANGE`` / ``BREAKING-CHANGE``
  footer) is a *major* change;
- ``feat`` is a *minor* change;
- ``fix`` is a *patch* change;
- anything else leaves the version untouched.

For versions ``>= 1.0.0`` these map directly onto major/minor/patch bumps.
For pre-1.0 versions (``0.y.z``) the public API is not yet stable, so a
breaking change bumps the minor component and a feature or fix bumps the
patch component.

``render_release_notes`` produces Markdown with the sections *Breaking
changes*, *Features*, *Fixes* and *Other changes* (empty sections omitted),
keeping input order within each section so the output is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "Commit",
    "Release",
    "parse_commit",
    "parse_version",
    "next_version",
    "bump_level",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]*(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+|[ \t]+#[ \t]*)(?P<value>.*)$"
)
_BREAKING_FOOTER_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_LEVELS = {"none": 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class Commit:
    """Parsed commit message.

    ``type``, ``scope`` and ``subject`` are ``None`` for non-conventional
    messages, whose first line is kept in ``header``.
    """

    raw: str
    header: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    subject: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`."""

    version: str
    previous_version: str
    bump: str
    markdown: str


def _split_message(message: str) -> tuple[str, list[str]]:
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "", []
    return lines[0].strip(), lines[1:]


def parse_commit(message: str) -> Commit:
    """Parse one commit message according to Conventional Commits 1.0.0."""
    header, rest = _split_message(message)
    raw = message

    match = _HEADER_RE.match(header)
    if not match:
        return Commit(raw=raw, header=header, conventional=False, body="\n".join(rest).strip())

    breaking = match.group("breaking") == "!"

    # Split the rest into blank-line separated paragraphs. The trailing run of
    # paragraphs whose first line is a footer ("Token: value" / "Token #value")
    # forms the footer block; everything before it is the body.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in rest:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    footer_start = len(paragraphs)
    while footer_start > 0 and _FOOTER_RE.match(paragraphs[footer_start - 1][0].strip()):
        footer_start -= 1
    body = "\n\n".join("\n".join(p) for p in paragraphs[:footer_start]).strip()

    footers: list[tuple[str, str]] = []
    for para in paragraphs[footer_start:]:
        for line in para:
            fm = _FOOTER_RE.match(line.strip()) if not line[:1].isspace() else None
            if fm:
                token = fm.group("token")
                if token.upper() in _BREAKING_FOOTER_TOKENS:
                    token = "BREAKING CHANGE"
                footers.append((token, fm.group("value").strip()))
            elif footers:
                tok, val = footers[-1]
                footers[-1] = (tok, (val + "\n" + line.strip()).strip())

    breaking_description: str | None = None
    for token, value in footers:
        if token == "BREAKING CHANGE":
            breaking = True
            breaking_description = value

    return Commit(
        raw=raw,
        header=header,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope").strip() if match.group("scope") is not None else None,
        subject=match.group("subject"),
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[Commit]) -> str:
    """Return the SemVer-independent change level: ``major``, ``minor``, ``patch`` or ``none``."""
    level = "none"
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            this = "major"
        elif commit.type == "feat":
            this = "minor"
        elif commit.type == "fix":
            this = "patch"
        else:
            this = "none"
        if _LEVELS[this] > _LEVELS[level]:
            level = this
    return level


def _as_commits(messages: Iterable[str | Commit]) -> list[Commit]:
    return [m if isinstance(m, Commit) else parse_commit(m) for m in messages]


def next_version(base_version: str, messages: Iterable[str | Commit]) -> str:
    """Return the next version for ``base_version`` given commit messages.

    Returns ``base_version`` unchanged (normalised, without ``v``) when no
    commit warrants a release.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(_as_commits(messages))
    if level == "none":
        return f"{major}.{minor}.{patch}"
    if major == 0:
        # Pre-1.0: breaking -> minor, feat/fix -> patch.
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: Commit) -> str:
    if not commit.conventional:
        return f"- {commit.header}"
    text = commit.subject or ""
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str | Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections, in order: ``Breaking changes``, ``Features``, ``Fixes``,
    ``Other changes``. Empty sections are omitted. Non-conventional commits
    and conventional types other than ``feat``/``fix`` go to *Other changes*.
    A breaking commit appears only under *Breaking changes*.
    """
    commits = _as_commits(messages)
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.conventional and commit.breaking:
            breaking.append(_entry(commit))
        elif commit.conventional and commit.type == "feat":
            features.append(_entry(commit))
        elif commit.conventional and commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit))

    heading = f"## {version.strip().lstrip('v')}"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    sections: Sequence[tuple[str, list[str]]] = (
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    )
    for title, entries in sections:
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(entries)
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Iterable[str | Commit], date: str | None = None) -> Release:
    """Compute the next version and its release notes in one call."""
    commits = _as_commits(messages)
    version = next_version(base_version, commits)
    return Release(
        version=version,
        previous_version=base_version.strip().lstrip("v"),
        bump=bump_level(commits),
        markdown=render_release_notes(version, commits, date=date),
    )
