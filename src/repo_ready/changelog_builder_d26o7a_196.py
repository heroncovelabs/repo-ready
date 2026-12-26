"""Conventional Commits parsing and deterministic SemVer changelog building.

Three public entry points:

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject and footers).  Messages that do not follow the Conventional Commits
  header format are returned with ``conventional=False`` instead of raising.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commits.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.

Version rules
-------------
Above 1.0.0 (standard SemVer):

- breaking change -> major bump (minor and patch reset to 0);
- ``feat`` -> minor bump;
- ``fix`` / ``perf`` -> patch bump;
- anything else (``docs``, ``chore``, non-conventional messages, ...) -> no bump.

Pre-1.0 (``0.y.z``, where anything may change), the usual 0.x convention:

- breaking change -> minor bump (``0.y.z`` -> ``0.(y+1).0``), never 1.0.0;
- ``feat`` -> minor bump;
- ``fix`` / ``perf`` -> patch bump;
- anything else -> no bump.

The highest bump among all commits wins.  With no bumping commits the base
version is returned unchanged.  The output depends only on the inputs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

# Header: type, optional (scope), optional "!", ": ", non-empty subject.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
# Footer line: "Token: value" or "Token #value"; "BREAKING CHANGE" and
# "BREAKING-CHANGE" are accepted as tokens.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]?| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

GROUP_BREAKING = "Breaking Changes"
GROUP_FEATURES = "Features"
GROUP_FIXES = "Fixes"
GROUP_OTHER = "Other Changes"
_GROUP_ORDER = (GROUP_BREAKING, GROUP_FEATURES, GROUP_FIXES, GROUP_OTHER)

_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False``, ``breaking_description`` is ``None`` and
    ``description`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    body: str
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def group(self) -> str:
        """Release-notes group this commit belongs to."""
        if self.breaking:
            return GROUP_BREAKING
        if self.type == "feat":
            return GROUP_FEATURES
        if self.type in _PATCH_TYPES:
            return GROUP_FIXES
        return GROUP_OTHER


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    Raises :class:`ValueError` for non-string or blank input.
    """
    if not isinstance(message, str):
        raise ValueError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be blank")

    lines = text.split("\n")
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            description=header.strip(),
            body="\n".join(lines[1:]).strip("\n"),
        )

    rest = lines[1:]
    # Footers start at the first footer-looking line that follows a blank line.
    footer_start = len(rest)
    for index in range(1, len(rest)):
        if rest[index - 1].strip() == "" and _FOOTER_RE.match(rest[index]):
            footer_start = index
            break
    # The footer block may also begin directly after the header when the
    # header is followed by a blank line and nothing else.
    body_lines = rest[:footer_start]
    footer_lines = rest[footer_start:]

    footers: list[tuple[str, str]] = []
    for line in footer_lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif footers and line.strip():
            # Continuation of a multi-line footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())

    breaking_values = [
        value for token, value in footers if token.replace("-", " ") == "BREAKING CHANGE"
    ]
    breaking = match.group("breaking") == "!" or bool(breaking_values)
    breaking_description = None
    if breaking:
        described = [value for value in breaking_values if value]
        breaking_description = described[0] if described else match.group("subject").strip()

    body = "\n".join(body_lines).strip("\n")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope").strip() if match.group("scope") is not None else None,
        description=match.group("subject").strip(),
        body=body,
        footers=tuple(footers),
        breaking=breaking,
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into a tuple.

    Pre-release and build suffixes are rejected.
    """
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _bump_level(commit: ParsedCommit) -> int:
    """0 = none, 1 = patch, 2 = minor, 3 = breaking."""
    if commit.breaking:
        return 3
    if not commit.conventional:
        return 0
    if commit.type == "feat":
        return 2
    if commit.type in _PATCH_TYPES:
        return 1
    return 0


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next version after *base* for *commits*.

    Commits may be :class:`ParsedCommit` objects or raw message strings.
    Returns *base* (normalised, without a ``v`` prefix) when nothing bumps.
    """
    major, minor, patch = parse_version(base)
    level = 0
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        level = max(level, _bump_level(parsed))

    if level == 0:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        # Pre-1.0: breaking changes and features both bump the minor version.
        if level >= 2:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _format_entry(commit: ParsedCommit) -> str:
    if commit.breaking:
        text = commit.breaking_description or commit.description
        if commit.scope:
            return f"- **{commit.scope}:** {text}"
        return f"- {text}"
    if commit.conventional:
        if commit.scope:
            return f"- **{commit.scope}:** {commit.description}"
        return f"- {commit.description}"
    return f"- {commit.description}"


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit | str],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for *version*.

    Each commit appears once, in the first group it matches: breaking changes,
    features, fixes, then other changes.  Within a group entries are sorted by
    scope, description and raw message so the output does not depend on the
    input order.  Empty groups are omitted.  *date* is written verbatim in the
    heading when given.
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    version = version.strip()
    if version.startswith("v"):
        version = version[1:]
    heading = f"## [{version}]"
    if date:
        heading += f" - {date}"
    lines = [heading]

    for group in _GROUP_ORDER:
        members = sorted(
            (c for c in parsed if c.group == group),
            key=lambda c: (c.scope or "", c.description, c.raw),
        )
        if not members:
            continue
        lines.append("")
        lines.append(f"### {group}")
        lines.append("")
        lines.extend(_format_entry(c) for c in members)
    return "\n".join(lines) + "\n"
