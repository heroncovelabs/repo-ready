"""Conventional Commits parsing and deterministic SemVer release notes.

Public API:

- :func:`parse_commit` turns one commit message into a :class:`Commit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject, body and footers). Messages that do not follow the convention are
  returned with ``conventional=False`` instead of raising.
- :func:`bump_level` derives ``"major"``, ``"minor"``, ``"patch"`` or ``None``
  from a commit list.  Pre-1.0 (``0.x``) rules apply when the base major is
  ``0``: a breaking change bumps the *minor* version, ``feat`` bumps the minor
  version and ``fix`` bumps the patch version, following the common
  release-please convention for pre-major projects.
- :func:`next_version` applies that bump to a ``MAJOR.MINOR.PATCH`` base.
- :func:`render_release_notes` renders grouped Markdown.  Sections appear in
  the order *Breaking Changes*, *Features*, *Bug Fixes*, *Other Changes*; each
  commit appears in exactly one section and entries are sorted, so the output
  does not depend on the order of the input list.

Everything is pure and deterministic: no clock, no git access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "Commit",
    "parse_commit",
    "parse_commits",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``subject`` is then the first line of the message.  ``type`` is stored in
    lower case.  ``breaking`` is true when the header has ``!`` or a
    ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer exists.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()
    bang: bool = False
    breaking_description: str | None = None
    breaking: bool = False


def parse_commit(message: str) -> Commit:
    """Parse a single commit message.

    Non-conventional input never raises; it yields ``conventional=False`` with
    the first line as the subject.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    first = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(first)
    if match is None:
        return Commit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=first,
            breaking=False,
        )

    rest = lines[1:]
    # Split the remainder into blank-line separated paragraphs.  A paragraph
    # whose first line looks like a footer (``Token: value`` or
    # ``BREAKING CHANGE: value``) starts the footer block; later lines that
    # do not look like footers continue the previous footer value.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in rest:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line.rstrip())
    if current:
        paragraphs.append(current)

    body_parts: list[str] = []
    footers: list[tuple[str, str]] = []
    for paragraph in paragraphs:
        if _FOOTER_RE.match(paragraph[0]):
            for line in paragraph:
                footer = _FOOTER_RE.match(line)
                if footer is not None:
                    footers.append((footer.group("token"), footer.group("value").strip()))
                else:
                    token, value = footers[-1]
                    footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:
            body_parts.append("\n".join(paragraph))

    breaking_footers = [value for token, value in footers if token in _BREAKING_TOKENS]
    bang = match.group("bang") is not None
    breaking = bang or bool(breaking_footers)
    description = breaking_footers[0] if breaking_footers else None
    return Commit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body="\n\n".join(body_parts),
        footers=tuple(footers),
        bang=bang,
        breaking_description=description,
        breaking=breaking,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Sequence[Commit | str], base_version: str = "1.0.0") -> str | None:
    """Return the SemVer component to bump for ``commits``, or ``None``.

    Strings are parsed as commit messages.  Non-conventional commits never
    trigger a release.  Pre-1.0 rules apply when the base major is ``0``.
    """
    major, _, _ = _parse_version(base_version)
    parsed = _coerce(commits)
    if any(c.conventional and c.breaking for c in parsed):
        return "minor" if major == 0 else "major"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "minor"
    if any(c.conventional and c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Sequence[Commit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``commits``.

    If no commit warrants a release the base version is returned unchanged.
    Bumping a component resets the components after it to zero.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_key(commit: Commit) -> str:
    if commit.conventional and commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.conventional and _section_key(commit) == "other":
        scope = f"({commit.scope})" if commit.scope else ""
        text = f"{commit.type}{scope}: {text}"
    elif commit.conventional and commit.scope:
        text = f"**{commit.scope}:** {text}"
    line = f"- {text}"
    if commit.breaking and commit.breaking_description:
        line += f"\n  - BREAKING: {commit.breaking_description}"
    return line


def render_release_notes(
    version: str,
    commits: Sequence[Commit | str],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    The heading is ``## <version>`` (``## <version> (<date>)`` when ``date`` is
    given).  Empty sections are omitted.  The output always ends with a single
    newline.
    """
    heading = f"## {version.strip()}"
    if date:
        heading += f" ({date.strip()})"

    buckets: dict[str, list[tuple[tuple[str, str, str], Commit]]] = {k: [] for k, _ in _SECTIONS}
    for commit in _coerce(commits):
        key = (commit.scope or "", commit.subject, commit.raw)
        buckets[_section_key(commit)].append((key, commit))

    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(buckets[key], key=lambda item: item[0])
        if not entries:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(commit) for _, commit in entries)
    return "\n".join(lines) + "\n"
