"""Conventional Commits parser and deterministic SemVer changelog builder.

The module offers three pure, side-effect free helpers:

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
  subject).  Messages that do not follow the convention are still returned,
  with ``conventional`` set to ``False`` and ``type`` set to ``None``.
- :func:`next_version` computes the next SemVer version from a base version and
  a list of commits.  Bump rules:

  * breaking change -> major bump (minor bump while the major version is ``0``,
    because pre-1.0 releases may break compatibility on minor bumps);
  * ``feat`` -> minor bump in every series;
  * ``fix`` / ``perf`` -> patch bump;
  * any other type, or a non-conventional message, does not bump the version.

  When no commit calls for a bump, the base version is returned unchanged.
  Lower-precedence bumps never overrule higher ones: the largest bump wins.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed section order *Breaking Changes*, *Features*, *Bug Fixes*,
  *Other Changes*.  Commits keep their input order inside each section, so the
  output is fully determined by its inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are normalised to lower case type and verbatim scope
    text (``None`` when absent).  ``subject`` is the header description.
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` /
    ``BREAKING-CHANGE`` footer; ``breaking_description`` holds the footer text
    when present.  ``raw`` is the original message, unchanged.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default=())
    breaking: bool = False
    breaking_description: Optional[str] = None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    Non-conventional messages never raise; their ``subject`` is the first line
    of the message and ``conventional`` is ``False``.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")

    text = message.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            subject=header,
            body=_strip_blank_edges("\n".join(rest)),
        )

    body_lines, footers = _split_body_and_footers(rest)
    breaking_footers = [v for t, v in footers if _is_breaking_token(t)]
    scope = match.group("scope")
    breaking = bool(match.group("bang")) or bool(breaking_footers)
    breaking_description = breaking_footers[0].strip() if breaking_footers else None

    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        body=_strip_blank_edges("\n".join(body_lines)),
        footers=tuple(footers),
        breaking=breaking,
        breaking_description=breaking_description,
    )


def _is_breaking_token(token: str) -> bool:
    return token in ("BREAKING CHANGE", "BREAKING-CHANGE")


def _split_body_and_footers(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split message lines after the header into body lines and footers.

    The footer block is the trailing run of paragraphs that begins with a
    footer line.  Footer continuation lines (indented or not) are appended to
    the preceding footer value.
    """
    # Find the start of the trailing footer block: the first footer line that
    # is preceded by a blank line (or is directly after the header's blank
    # separator) and such that every later non-blank line is a footer line or
    # a continuation of one.
    start = None
    for i, line in enumerate(lines):
        if _FOOTER_RE.match(line) and (i == 0 or lines[i - 1].strip() == ""):
            if all(
                _FOOTER_RE.match(later) or later.strip() == "" or later[:1] in (" ", "\t")
                for later in lines[i:]
            ):
                start = i
                break
    if start is None:
        return list(lines), []

    footers: list[tuple[str, str]] = []
    for line in lines[start:]:
        if not line.strip():
            continue
        m = _FOOTER_RE.match(line)
        if m is not None:
            footers.append((m.group("token"), m.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value} {line.strip()}".strip())
    return list(lines[:start]), footers


def _strip_blank_edges(text: str) -> str:
    return text.strip("\n").strip()


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a plain ``MAJOR.MINOR.PATCH`` version (optional ``v`` prefix)."""
    match = _VERSION_RE.match(version.strip() if isinstance(version, str) else "")
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


def _bump_for(commit: ConventionalCommit, major: int) -> Optional[str]:
    if commit.breaking:
        return "minor" if major == 0 else "major"
    if not commit.conventional:
        return None
    if commit.type == "feat":
        return "minor"
    if commit.type in ("fix", "perf"):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version for ``base`` given ``commits``.

    The largest bump required by any commit is applied once.  With no bumping
    commits the base version is returned normalised (without a ``v`` prefix).
    """
    major, minor, patch = parse_version(base)
    level: Optional[str] = None
    for commit in commits:
        candidate = _bump_for(commit, major)
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return commit.subject or commit.raw.strip()
    if commit.breaking:
        text = commit.breaking_description or commit.subject
    else:
        text = commit.subject
    if commit.scope:
        return f"**{commit.scope}:** {text}"
    return text


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under *Breaking Changes*.  Sections with
    no entries are omitted.  ``date`` (free text, e.g. ``2024-01-31``) is
    appended to the heading when given.
    """
    parsed_version = parse_version(version)
    normalised = "{}.{}.{}".format(*parsed_version)
    heading = f"## {normalised}"
    if date:
        heading += f" ({date})"

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_key(commit)].append(_entry(commit))

    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(f"- {entry}" for entry in groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
