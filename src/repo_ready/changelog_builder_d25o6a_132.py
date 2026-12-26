"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`
(type, optional scope, breaking flag, subject, body and footers).  Messages
that do not follow the Conventional Commits shape are returned with
``conventional`` set to ``False`` instead of raising, so callers can still
list them under "other changes".

``next_version`` computes the next SemVer version from a base version and a
list of commits:

- a breaking change bumps MAJOR (``0.x`` pre-1.0 rule: a breaking change bumps
  MINOR instead, because ``0.x`` releases are allowed to break compatibility);
- otherwise a ``feat`` bumps MINOR (``0.x``: MINOR is kept for features too);
- otherwise any remaining commit that is a ``fix`` or ``perf`` bumps PATCH;
- with no bumping commits the version is unchanged.

``render_release_notes`` renders grouped Markdown with sections ordered as
breaking changes, features, fixes and other changes.  Output is fully
deterministic for a given input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_ORDER = ("breaking", "features", "fixes", "other")
_SECTION_TITLES = {
    "breaking": "Breaking Changes",
    "features": "Features",
    "fixes": "Fixes",
    "other": "Other Changes",
}
_FIX_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are normalised to lower case; ``scope`` is ``None``
    when absent.  ``breaking`` is true when the header has ``!`` or a
    ``BREAKING CHANGE`` footer exists.  ``conventional`` is ``False`` for
    messages that do not match the Conventional Commits header; in that case
    ``type`` is ``""`` and ``subject`` holds the first line verbatim.
    ``footers`` is a tuple of ``(token, value)`` pairs.
    """

    raw: str
    conventional: bool
    type: str
    scope: str | None
    breaking: bool
    subject: str
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or contains only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header = lines[0].strip()
    rest = lines[1:]

    # Split body and footers: footers are the trailing paragraph(s) made of
    # "Token: value" or "Token #value" lines.  Continuation lines of a footer
    # are indented or follow a footer line without a blank line in between.
    while rest and not rest[-1].strip():
        rest.pop()
    footer_start = len(rest)
    for index in range(len(rest) - 1, -1, -1):
        line = rest[index]
        if not line.strip():
            break
        if _FOOTER_RE.match(line) or line[:1] in (" ", "\t"):
            footer_start = index
        else:
            break
    if footer_start < len(rest) and footer_start > 0 and rest[footer_start - 1].strip():
        # A footer block must be preceded by a blank line; otherwise the
        # block is body text.
        footer_start = len(rest)
    if footer_start < len(rest) and not _FOOTER_RE.match(rest[footer_start]):
        footer_start = len(rest)

    body_lines = rest[:footer_start]
    footer_lines = rest[footer_start:]

    footers: list[tuple[str, str]] = []
    for line in footer_lines:
        match = _FOOTER_RE.match(line)
        if match is not None:
            token = match.group("token").replace("BREAKING-CHANGE", "BREAKING CHANGE")
            footers.append((token, match.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())

    body = "\n".join(body_lines).strip()

    header_match = _HEADER_RE.match(header)
    if header_match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type="",
            scope=None,
            breaking=any(token == "BREAKING CHANGE" for token, _ in footers),
            subject=header,
            body=body,
            footers=tuple(footers),
        )

    scope = header_match.group("scope")
    if scope is not None:
        scope = scope.strip().lower() or None
    subject = header_match.group("subject").strip()
    breaking = header_match.group("breaking") is not None or any(
        token == "BREAKING CHANGE" for token, _ in footers
    )
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=header_match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        subject=subject,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a plain ``MAJOR.MINOR.PATCH``.

    A leading ``v`` is accepted.  Raises :class:`TypeError` for non-strings
    and :class:`ValueError` for anything else that is not a plain release.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    text = version[1:] if version[:1] in ("v", "V") else version
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    Pre-1.0 (``0.x``) rules: a breaking change bumps MINOR, a feature bumps
    MINOR, a fix bumps PATCH.  From 1.0.0 on: breaking bumps MAJOR, feature
    bumps MINOR, fix bumps PATCH.  Non-conventional commits never bump.
    Returns ``base_version`` normalised to ``MAJOR.MINOR.PATCH`` when nothing
    bumps.  Raises :class:`TypeError` for a non-:class:`ConventionalCommit`
    item.
    """
    major, minor, patch = parse_version(base_version)
    level = 0  # 3 = breaking, 2 = feature, 1 = fix
    for commit in commits:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError("commits must contain ConventionalCommit items")
        if not commit.conventional:
            continue
        if commit.breaking:
            level = max(level, 3)
        elif commit.type == "feat":
            level = max(level, 2)
        elif commit.type in _FIX_TYPES:
            level = max(level, 1)

    if level == 0:
        return f"{major}.{minor}.{patch}"
    if level == 3:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == 2:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_for(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return "other"
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "features"
    if commit.type in _FIX_TYPES:
        return "fixes"
    return "other"


def _entry_line(commit: ConventionalCommit) -> str:
    subject = commit.subject or commit.raw.strip()
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}**: {subject}"
    return f"- {subject}"


def render_release_notes(
    version: str, commits: Sequence[ConventionalCommit]
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The output starts with ``## <version>`` and then one ``### <title>``
    section per non-empty group, in the order Breaking Changes, Features,
    Fixes, Other Changes.  Entries inside a group are sorted by
    ``(scope, subject)`` so the result does not depend on input order.  With
    no commits a single ``_No changes._`` line is rendered.  Raises
    :class:`TypeError` for non-:class:`ConventionalCommit` items and
    :class:`ValueError` for an invalid ``version``.
    """
    parse_version(version)
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key in _SECTION_ORDER}
    items = list(commits)
    for commit in items:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError("commits must contain ConventionalCommit items")
        groups[_section_for(commit)].append(commit)

    lines = [f"## {version}", ""]
    if not items:
        lines.append("_No changes._")
        return "\n".join(lines) + "\n"

    for key in _SECTION_ORDER:
        group = groups[key]
        if not group:
            continue
        group.sort(key=lambda c: (c.scope or "", c.subject, c.raw))
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(_entry_line(c) for c in group)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
