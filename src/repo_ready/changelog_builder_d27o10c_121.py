"""Conventional Commits parsing and deterministic SemVer/changelog building.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, the subject, and footers (including
  ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footers).  Messages that do not
  follow the convention are returned with ``conventional=False`` instead of
  raising.
- :func:`determine_bump` / :func:`next_version` compute the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` and a commit list.

  * Breaking change: ``major + 1`` (``.0.0``) for versions >= 1.0.0.
    Pre-1.0 (``0.x``): the minor component is bumped instead, the patch
    resets to ``0`` and the major stays ``0``.
  * ``feat``: ``minor + 1`` for versions >= 1.0.0.  Pre-1.0: patch bump.
  * ``fix`` / ``perf`` / ``revert``: patch bump, at any version.
  * Anything else (non-conventional, ``docs``, ``chore``...) does not bump.

- :func:`render_release_notes` renders grouped Markdown in a fixed order:
  Breaking Changes, Features, Fixes, Other Changes.

Everything is standard-library only and the output depends only on the
inputs, so identical inputs always produce byte-identical results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "Commit",
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "group_commits",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BREAKING_TOKEN = "BREAKING CHANGE"

# Section order used by render_release_notes.
_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)
_FIX_TYPES = frozenset({"fix", "perf", "revert"})


@dataclass(frozen=True)
class Footer:
    token: str
    value: str


@dataclass(frozen=True)
class ParsedCommit:
    """Result of :func:`parse_commit`.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` holds the first line.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[Footer, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Commit:
    """A commit with its message and optional identifier (e.g. short hash)."""

    message: str
    sha: str | None = None


def _split_footers(lines: Sequence[str]) -> tuple[list[str], list[Footer]]:
    """Split trailing footer paragraph(s) from the body lines.

    A footer block starts at the last blank-line-separated paragraph whose
    first line looks like ``Token: value`` or ``Token #value``.  Lines that
    do not start a new token continue the previous footer value.
    """
    # Find the start of the trailing paragraph(s) that are footers.
    footer_start = None
    idx = len(lines)
    # Walk backwards over paragraphs.
    while idx > 0:
        para_end = idx
        while idx > 0 and lines[idx - 1].strip() != "":
            idx -= 1
        para = lines[idx:para_end]
        if not para or not _FOOTER_RE.match(para[0]):
            break
        footer_start = idx
        # Skip the blank separator line before this paragraph.
        if idx > 0 and lines[idx - 1].strip() == "":
            idx -= 1
        else:
            break
    if footer_start is None:
        return list(lines), []

    body_lines = list(lines[:footer_start])
    while body_lines and body_lines[-1].strip() == "":
        body_lines.pop()

    footers: list[Footer] = []
    for line in lines[footer_start:]:
        if line.strip() == "":
            continue
        match = _FOOTER_RE.match(line)
        if match:
            token = match.group("token")
            if token.upper().replace("-", " ") == "BREAKING CHANGE":
                token = "BREAKING CHANGE"
            footers.append(Footer(token=token, value=match.group("value").strip()))
        elif footers:
            prev = footers[-1]
            footers[-1] = Footer(token=prev.token, value=(prev.value + "\n" + line.strip()).strip())
    return body_lines, footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse a Conventional Commit message.

    ``message`` may contain a body and footers.  Line endings may be LF or
    CRLF.  Messages whose header does not match ``type(scope)!: subject``
    are returned as non-conventional commits.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body="\n".join(lines[1:]).strip("\n"),
        )

    rest = lines[1:]
    # Drop the single blank line that separates header from body.
    if rest and rest[0].strip() == "":
        rest = rest[1:]
    body_lines, footers = _split_footers(rest)

    breaking_footers = [f for f in footers if f.token == _BREAKING_TOKEN]
    breaking = bool(match.group("breaking")) or bool(breaking_footers)
    breaking_description = None
    if breaking_footers:
        breaking_description = breaking_footers[0].value or None
    if breaking and breaking_description is None and match.group("breaking"):
        breaking_description = match.group("subject").strip()

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=breaking_description,
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers."""
    match = _VERSION_RE.match(version.strip() if isinstance(version, str) else "")
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


def _commit_level(parsed: ParsedCommit, pre_1_0: bool) -> str | None:
    if not parsed.conventional:
        return None
    if parsed.breaking:
        return "minor" if pre_1_0 else "major"
    if parsed.type == "feat":
        return "patch" if pre_1_0 else "minor"
    if parsed.type in _FIX_TYPES:
        return "patch"
    return None


def _as_parsed(commits: Iterable[Commit | str]) -> list[ParsedCommit]:
    result = []
    for item in commits:
        message = item.message if isinstance(item, Commit) else item
        result.append(parse_commit(message))
    return result


def determine_bump(base: str, commits: Iterable[Commit | str]) -> str | None:
    """Return the strongest bump level (``major``/``minor``/``patch``) or ``None``."""
    major, _, _ = parse_version(base)
    pre_1_0 = major == 0
    best: str | None = None
    for parsed in _as_parsed(commits):
        level = _commit_level(parsed, pre_1_0)
        if _BUMP_RANK[level] > _BUMP_RANK[best]:
            best = level
    return best


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Compute the next version from ``base`` and ``commits``.

    Returns ``base`` normalised to ``MAJOR.MINOR.PATCH`` (no ``v`` prefix)
    when no commit calls for a release.
    """
    major, minor, patch = parse_version(base)
    level = determine_bump(base, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def group_commits(commits: Iterable[Commit | str]) -> dict[str, list[ParsedCommit]]:
    """Group parsed commits into the release-note sections.

    A breaking commit goes only into ``breaking``.  Otherwise ``feat`` goes
    to ``feat``, ``fix``/``perf``/``revert`` to ``fix``, and everything else
    (including non-conventional messages) to ``other``.  Input order is kept
    within each group.
    """
    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for parsed in _as_parsed(commits):
        if parsed.conventional and parsed.breaking:
            groups["breaking"].append(parsed)
        elif parsed.conventional and parsed.type == "feat":
            groups["feat"].append(parsed)
        elif parsed.conventional and parsed.type in _FIX_TYPES:
            groups["fix"].append(parsed)
        else:
            groups["other"].append(parsed)
    return groups


def _format_entry(parsed: ParsedCommit) -> str:
    if parsed.conventional:
        prefix = f"**{parsed.scope}:** " if parsed.scope else ""
        if parsed.breaking:
            text = parsed.subject
            if parsed.breaking_description and parsed.breaking_description != parsed.subject:
                text = f"{text} ({parsed.breaking_description})"
            return f"- {prefix}{text}"
        return f"- {prefix}{parsed.subject}"
    return f"- {parsed.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[Commit | str],
    date: str | None = None,
) -> str:
    """Render deterministic grouped Markdown release notes.

    The output starts with ``## [version]`` (plus `` - date`` when ``date``
    is given), then one ``###`` section per non-empty group in the order
    Breaking Changes, Features, Fixes, Other Changes.  Ends with a single
    newline.
    """
    parse_version(version)
    groups = group_commits(commits)
    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    for key, title in _SECTIONS:
        entries = groups[key]
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(_format_entry(p) for p in entries)
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
