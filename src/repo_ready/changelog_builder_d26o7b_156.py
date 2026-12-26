"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the subject,
  the body and the footers (including ``BREAKING CHANGE``/``BREAKING-CHANGE``).
  Messages that do not follow the convention are returned with
  ``conventional=False`` and never influence the version bump.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base version and a list of commits.  Pre-1.0 (``0.x``)
  versions follow the usual convention that a breaking change bumps MINOR and
  features/fixes bump PATCH; ``1.0.0`` is never reached implicitly.
- :func:`render_release_notes` renders grouped Markdown release notes with the
  sections ordered Breaking changes, Features, Bug fixes, Other changes.
  Output depends only on its inputs (commit order is preserved within a
  section), so the same input always produces the same text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Bug fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """The Conventional Commits parts of one commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False``, ``subject`` is the first line and ``footers``
    is empty.
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False
    breaking_descriptions: tuple[str, ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message into a :class:`ParsedCommit`."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, conventional=False, subject=header)

    rest = lines[1:]
    # Drop the blank line separating the header from the body/footers.
    while rest and not rest[0].strip():
        rest = rest[1:]

    body_lines: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footers = False
    for line in rest:
        footer = _FOOTER_RE.match(line)
        # A footer starts a footer section after a blank line (or at the top).
        starts_block = not body_lines or not body_lines[-1].strip()
        if footer is not None and (in_footers or starts_block):
            in_footers = True
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif in_footers and line.strip():
            # Continuation line of the previous footer.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        elif in_footers:
            continue
        else:
            body_lines.append(line)

    breaking_descriptions = tuple(
        value for token, value in footers if token in _BREAKING_TOKENS
    )
    body = "\n".join(body_lines).strip()
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body=body,
        footers=tuple(footers),
        breaking=bool(match.group("breaking")) or bool(breaking_descriptions),
        breaking_descriptions=breaking_descriptions,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a plain MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def determine_bump(commits: Iterable[ParsedCommit | str], base_version: str = "0.0.0") -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no release.

    Only conventional commits influence the bump.  Breaking changes give a
    major bump (a minor bump while the base is ``0.x``); ``feat`` gives minor
    (patch while ``0.x``); ``fix`` gives patch.
    """
    parsed = _as_parsed(commits)
    pre_1_0 = parse_version(base_version)[0] == 0
    if any(c.conventional and c.breaking for c in parsed):
        return "minor" if pre_1_0 else "major"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "patch" if pre_1_0 else "minor"
    if any(c.conventional and c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    When no commit warrants a release the base version is returned unchanged.
    """
    commit_list = _as_parsed(commits)
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(commit_list, base_version)
    if bump is None:
        return f"{major}.{minor}.{patch}"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date: Optional[str] = None,
) -> str:
    """Render a Markdown release section for ``version``.

    Each commit appears once, in the first matching section: breaking changes,
    features, bug fixes, then other changes (non-conventional commits and any
    other conventional types).  Empty sections are omitted.  ``date`` is
    included in the heading only when given, keeping output reproducible.
    """
    parsed = _as_parsed(commits)
    groups: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in parsed:
        groups[_section_key(commit)].append(commit)

    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in groups[key]:
            lines.append(_render_entry(commit))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _section_key(commit: ParsedCommit) -> str:
    if commit.conventional and commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _render_entry(commit: ParsedCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _as_parsed(commits: Iterable[ParsedCommit | str]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
