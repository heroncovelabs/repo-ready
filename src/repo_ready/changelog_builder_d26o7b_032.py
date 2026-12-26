"""Conventional Commits parsing, SemVer next-version, and release notes.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, the subject, body and footers, and reports
  whether the header is a Conventional Commit at all.
- :func:`determine_bump` / :func:`next_version` compute the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` and a list of commit messages,
  applying the pre-1.0 (``0.x``) rules: a breaking change bumps the minor
  version and a feature bumps the minor version, while fixes bump the patch.
- :func:`build_changelog` renders deterministic, grouped Markdown release
  notes ordered as: Breaking Changes, Features, Fixes, Other Changes.

Only the standard library is used and every output is a pure function of its
inputs (no clock, no randomness, order-independent within sections).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "determine_bump",
    "next_version",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
# Footer token: "Token: value" or "Token #value"; BREAKING CHANGE is the
# only multi-word token and must be upper case per the specification.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]?|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_CORE_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_ORDER = ("breaking", "feature", "fix", "other")
_SECTION_TITLES = {
    "breaking": "Breaking Changes",
    "feature": "Features",
    "fix": "Fixes",
    "other": "Other Changes",
}
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ParsedCommit:
    """Structured view of a single commit message."""

    raw_subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _split_footer_block(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split trailing paragraph(s) that look like footers from the body."""
    # Footers form the final paragraph(s) after a blank line; walk backwards
    # and collect contiguous footer lines (continuations are indented or plain
    # lines following a footer).
    idx = len(lines) - 1
    # Find the start of the last paragraph block.
    while idx >= 0 and lines[idx].strip() == "":
        idx -= 1
    block_end = idx + 1
    while idx >= 0 and lines[idx].strip() != "":
        idx -= 1
    block = lines[idx + 1 : block_end]
    if not block or not _FOOTER_RE.match(block[0]):
        return lines, []
    # Verify the block is entirely footers (or continuation of a footer).
    parsed: list[list[str]] = []
    for line in block:
        match = _FOOTER_RE.match(line)
        if match:
            parsed.append([match.group("token"), match.group("value")])
        elif parsed:
            parsed[-1][1] += "\n" + line.strip()
        else:  # pragma: no cover - guarded by the first-line check
            return lines, []
    footers = [
        ("BREAKING CHANGE" if token in _BREAKING_TOKENS else token, value.strip())
        for token, value in (tuple(item) for item in parsed)
    ]
    return lines[: idx + 1], footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    Non-conventional messages are returned with ``conventional=False``, the
    first line as ``raw_subject`` and ``subject`` set to the same text; they are
    never breaking.
    """
    text = (message or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(raw_subject=header, conventional=False, subject=header)

    rest_lines = lines[1:]
    # Skip the blank separator between header and body.
    while rest_lines and rest_lines[0].strip() == "":
        rest_lines = rest_lines[1:]
    rest_lines = [line.rstrip() for line in rest_lines]
    while rest_lines and rest_lines[-1] == "":
        rest_lines.pop()
    body_lines, footers = _split_footer_block(rest_lines)
    # Remove trailing blank lines left after footer removal.
    while body_lines and body_lines[-1] == "":
        body_lines.pop()

    breaking_desc: Optional[str] = None
    for token, value in footers:
        if token == "BREAKING CHANGE":
            breaking_desc = value
            break
    scope = match.group("scope")
    return ParsedCommit(
        raw_subject=header,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None and scope.strip() else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_desc is not None,
        breaking_description=breaking_desc,
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def _parse_core(version: str) -> tuple[int, int, int]:
    match = _SEMVER_CORE_RE.match(version.strip() if isinstance(version, str) else "")
    if not match:
        raise ValueError(f"invalid base version: {version!r} (expected MAJOR.MINOR.PATCH)")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: Iterable[str]) -> Optional[str]:
    """Return the strongest bump level required by ``commits``.

    Returns ``"major"`` for breaking changes, ``"minor"`` for ``feat``,
    ``"patch"`` for ``fix`` and ``None`` when nothing is release-worthy.
    Non-conventional commits never trigger a bump.
    """
    best: Optional[str] = None
    for message in commits:
        parsed = parse_commit(message)
        if not parsed.conventional:
            continue
        if parsed.breaking:
            level: Optional[str] = "major"
        elif parsed.type == "feat":
            level = "minor"
        elif parsed.type == "fix":
            level = "patch"
        else:
            level = None
        if _BUMP_RANK[level] > _BUMP_RANK[best]:
            best = level
    return best


def next_version(base_version: str, commits: Iterable[str]) -> str:
    """Compute the next SemVer version for ``commits`` on top of ``base_version``.

    Pre-1.0 rules (``0.x``): breaking changes and features both bump the minor
    version (``0.2.3`` -> ``0.3.0``), fixes bump the patch version. From 1.x
    onward breaking changes bump major, features minor, fixes patch. When no
    commit is release-worthy the base version is returned unchanged.
    """
    major, minor, patch = _parse_core(base_version)
    level = determine_bump(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major" or level == "minor":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry_text(parsed: ParsedCommit) -> str:
    if parsed.scope:
        return f"- **{parsed.scope}**: {parsed.subject}"
    return f"- {parsed.subject}"


def _section_for(parsed: ParsedCommit) -> str:
    if parsed.breaking:
        return "breaking"
    if parsed.type == "feat":
        return "feature"
    if parsed.type == "fix":
        return "fix"
    return "other"


def build_changelog(version: str, commits: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section: breaking changes first, then
    features, fixes and other changes. Within a section entries are sorted by
    scope and description so the output does not depend on commit order.
    Empty sections are omitted.
    """
    groups: dict[str, list[tuple[str, str, str]]] = {key: [] for key in _SECTION_ORDER}
    for message in commits:
        parsed = parse_commit(message)
        section = _section_for(parsed)
        sort_key = (parsed.scope or "", parsed.subject, parsed.raw_subject)
        groups[section].append((sort_key[0], sort_key[1], _entry_text(parsed)))

    lines = [f"## [{version}]", ""]
    for key in _SECTION_ORDER:
        entries = sorted(groups[key])
        if not entries:
            continue
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(text for _, _, text in entries)
        lines.append("")
    if len(lines) == 2:
        lines.append("_No notable changes._")
    return "\n".join(lines).rstrip("\n") + "\n"
