"""Conventional Commits parsing, SemVer next-version and release-note rendering.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, subject, footers and
  ``BREAKING CHANGE`` footer).  Messages that do not follow the convention are
  returned with ``conventional=False`` and are never treated as breaking.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a list of commits.  Breaking changes bump major, or minor while
  the major version is ``0``; ``feat`` bumps minor, or patch while the major
  version is ``0``; ``fix``/``perf``/``revert`` bump patch.  Anything else
  leaves the version unchanged.
- :func:`render_release_notes` renders deterministic Markdown grouped into
  Breaking Changes, Features, Fixes and Other Changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
# A footer token is ``Token: value`` or ``Token #value``; ``BREAKING CHANGE``
# and ``BREAKING-CHANGE`` are the two spellings reserved for breaking changes.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]+|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE"})
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf", "revert"})
_SECTION_ORDER = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    raw: str
    subject: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message (subject, optional body, optional footers)."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(raw=message, subject=header, conventional=False)

    scope = match.group("scope")
    scope = scope.strip() if scope is not None else None
    if scope == "":
        scope = None

    body_lines, footers = _split_body_and_footers(rest)
    breaking_descriptions = [v for t, v in footers if t in _BREAKING_TOKENS]
    breaking = bool(match.group("bang")) or bool(breaking_descriptions)
    description = breaking_descriptions[0] if breaking_descriptions else None

    return ConventionalCommit(
        raw=message,
        subject=match.group("subject"),
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        breaking_description=description,
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def _split_body_and_footers(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body text and trailing footers.

    The footer block starts at the first paragraph (after a blank line) whose
    first line is a footer token; subsequent non-footer lines continue the
    previous footer value.
    """
    # Find the start of the footer block: a blank-line-separated paragraph
    # whose first line is a footer.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(current)

    footer_start = None
    for index in range(len(paragraphs) - 1, -1, -1):
        if _FOOTER_RE.match(paragraphs[index][0]):
            footer_start = index
        else:
            break
    if footer_start is None:
        footer_start = len(paragraphs)

    body_paragraphs = paragraphs[:footer_start]
    footer_paragraphs = paragraphs[footer_start:]

    footers: list[tuple[str, str]] = []
    for paragraph in footer_paragraphs:
        for line in paragraph:
            m = _FOOTER_RE.match(line)
            if m is not None:
                footers.append((_normalize_token(m.group("token")), m.group("value").strip()))
            elif footers:
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}".strip())
            else:
                # Not a footer line; treat as body (cannot happen for the
                # first line of a footer paragraph, but guard anyway).
                body_paragraphs.append([line])

    body_lines: list[str] = []
    for i, paragraph in enumerate(body_paragraphs):
        if i:
            body_lines.append("")
        body_lines.extend(paragraph)
    return body_lines, footers


def _normalize_token(token: str) -> str:
    if token.upper().replace("-", " ") == "BREAKING CHANGE":
        return "BREAKING CHANGE"
    return token


def bump_level(base: str, commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    ``base`` determines the pre-1.0 rules: when its major version is ``0`` a
    breaking change is reported as ``"minor"`` and a feature as ``"patch"``.
    """
    major, _, _ = _parse_version(base)
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "minor" if major == 0 else "major"
        elif commit.type in _FEATURE_TYPES:
            candidate = "patch" if major == 0 else "minor"
        elif commit.type in _FIX_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    Returns ``base`` (normalized without a leading ``v``) when no commit
    warrants a release.
    """
    major, minor, patch = _parse_version(base)
    level = bump_level(base, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if not commit.conventional:
        return "Other Changes"
    if commit.type in _FEATURE_TYPES:
        return "Features"
    if commit.type in _FIX_TYPES:
        return "Fixes"
    return "Other Changes"


def _entry_line(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    line = f"- {text}"
    if commit.breaking and commit.breaking_description:
        line += f" ({commit.breaking_description})"
    return line


def render_release_notes(version: str, commits: Iterable[ConventionalCommit], date: str | None = None) -> str:
    """Render a Markdown release section for ``version``.

    Each commit appears once, in the first matching section of Breaking
    Changes, Features, Fixes, Other Changes.  Entries inside a section are
    sorted by scope, subject and raw message, so output does not depend on
    input order.  Empty sections are omitted.
    """
    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        grouped[_section_for(commit)].append(commit)

    lines = [heading, ""]
    for name in _SECTION_ORDER:
        items = sorted(grouped[name], key=lambda c: ((c.scope or ""), c.subject, c.raw))
        if not items:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(_entry_line(c) for c in items)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
