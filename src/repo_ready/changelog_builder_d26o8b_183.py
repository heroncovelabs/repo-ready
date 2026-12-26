"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits one commit message into its Conventional Commits
parts: ``type``, optional ``scope``, the breaking marker ``!``, the subject,
body and footers, and whether a ``BREAKING CHANGE`` / ``BREAKING-CHANGE``
footer is present.  Messages that do not follow the convention are returned
with ``conventional=False`` instead of raising, so callers can still list them.

``next_version`` computes the next SemVer version from a base version and a
commit list.  Rules:

- any breaking commit bumps the major component (for ``0.x`` versions a
  breaking change bumps the minor component instead, and the major stays 0);
- otherwise a ``feat`` commit bumps the minor component (for ``0.x`` versions
  too: a feature bumps the minor only);
- otherwise a ``fix`` or ``perf`` commit bumps the patch component;
- otherwise the version is unchanged.

Bumping a component resets the lower components to zero.  Pre-release and
build metadata on the base version are dropped from the result.

``render_release_notes`` groups commits into Markdown sections in the fixed
order: breaking changes, features, fixes, other changes.  The output depends
only on its inputs, so identical input always renders identical text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "Commit",
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)

_SECTION_ORDER = ("breaking", "feature", "fix", "other")
_SECTION_TITLES = {
    "breaking": "Breaking Changes",
    "feature": "Features",
    "fix": "Fixes",
    "other": "Other Changes",
}
_FIX_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A commit identified by its hash and full message."""

    sha: str
    message: str


@dataclass(frozen=True)
class ParsedCommit:
    """The parsed form of one commit message.

    ``type``, ``scope`` and ``subject`` are ``None`` when the message is not a
    Conventional Commit (``conventional`` is then ``False``).  ``scope`` is
    ``None`` when the header has no ``(scope)``.  ``breaking`` is ``True`` for
    either a ``!`` marker or a ``BREAKING CHANGE`` footer.  ``footers`` maps
    each footer token to the list of its values, in message order.
    """

    sha: str
    message: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str | None
    body: str
    breaking: bool
    breaking_description: str | None = None
    footers: dict[str, list[str]] = field(default_factory=dict)


def parse_commit(message: str, sha: str = "") -> ParsedCommit:
    """Parse one commit ``message``.

    ``sha`` is stored verbatim on the result.  Raises :class:`TypeError` when
    ``message`` or ``sha`` is not a string.  A message that does not match the
    Conventional Commits header format is returned with ``conventional=False``.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not isinstance(sha, str):
        raise TypeError("sha must be a str")

    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return ParsedCommit(
            sha=sha,
            message=message,
            conventional=False,
            type=None,
            scope=None,
            subject=None,
            body=text,
            breaking=False,
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    subject = match.group("subject").strip()
    rest = lines[1:]

    # Footers are the trailing paragraph(s) whose lines look like
    # "Token: value" or "Token #value".  The body is everything before them.
    footer_start = len(rest)
    footer_lines: list[tuple[str, str]] = []
    while footer_start > 0:
        candidate = rest[footer_start - 1]
        if candidate.strip() == "":
            footer_start -= 1
            continue
        footer_match = _FOOTER_RE.match(candidate)
        if footer_match is None:
            break
        footer_lines.append((footer_match.group("token"), footer_match.group("value").strip()))
        footer_start -= 1
    footer_lines.reverse()
    body_lines = rest[:footer_start]
    body = "\n".join(body_lines).strip()

    footers: dict[str, list[str]] = {}
    for token, value in footer_lines:
        footers.setdefault(token, []).append(value)

    breaking_values = footers.get("BREAKING CHANGE", []) + footers.get(
        "BREAKING-CHANGE", []
    )
    breaking = match.group("bang") is not None or bool(breaking_values)
    description = breaking_values[0] if breaking_values else None
    if description is None and match.group("bang") is not None:
        description = subject

    return ParsedCommit(
        sha=sha,
        message=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=subject,
        body=body,
        breaking=breaking,
        breaking_description=description,
        footers=footers,
    )


def parse_commits(commits: Iterable[Commit]) -> list[ParsedCommit]:
    """Parse every :class:`Commit` in ``commits``, preserving order.

    Raises :class:`TypeError` if an item is not a :class:`Commit`.
    """
    parsed: list[ParsedCommit] = []
    for item in commits:
        if not isinstance(item, Commit):
            raise TypeError("commits must contain Commit instances")
        parsed.append(parse_commit(item.message, item.sha))
    return parsed


def _as_parsed(commits: Iterable[Commit | ParsedCommit]) -> list[ParsedCommit]:
    """Normalize ``commits`` into a list of :class:`ParsedCommit`."""
    result: list[ParsedCommit] = []
    for item in commits:
        if isinstance(item, ParsedCommit):
            result.append(item)
        elif isinstance(item, Commit):
            result.append(parse_commit(item.message, item.sha))
        else:
            raise TypeError("commits must contain Commit or ParsedCommit instances")
    return result


def _parse_base(base: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a SemVer ``base`` string.

    A leading ``v`` and pre-release/build suffixes are accepted and dropped.
    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything that is not a valid version.
    """
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _SEMVER_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base semantic version: {base!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base: str, commits: Iterable[Commit | ParsedCommit]) -> str:
    """Return the next SemVer version after ``base`` for ``commits``.

    Bump rules (see module docstring):

    - breaking change: major bump, or minor bump when ``base`` is ``0.x``;
    - ``feat``: minor bump;
    - ``fix`` / ``perf``: patch bump;
    - otherwise the base version is returned unchanged.

    Raises :class:`TypeError` for a non-string base or a bad commit item and
    :class:`ValueError` for a malformed base version.
    """
    major, minor, patch = _parse_base(base)
    parsed = _as_parsed(commits)

    breaking = any(commit.breaking for commit in parsed if commit.conventional)
    features = any(
        commit.type == "feat" for commit in parsed if commit.conventional
    )
    fixes = any(
        commit.type in _FIX_TYPES for commit in parsed if commit.conventional
    )

    if breaking:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if features:
        return f"{major}.{minor + 1}.0"
    if fixes:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _format_entry(commit: ParsedCommit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    short = commit.sha[:7] if commit.sha else ""
    suffix = f" ({short})" if short else ""
    return f"- {scope}{commit.subject}{suffix}"


def render_release_notes(
    version: str, commits: Iterable[Commit | ParsedCommit]
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Output starts with ``## <version>`` and then one ``###`` section per
    non-empty group, in the order: Breaking Changes, Features, Fixes, Other
    Changes.  Non-conventional commits go to Other Changes with their full
    first line as the subject.  Within a group commits keep input order.
    Breaking commits are listed under Breaking Changes (with their
    description) and are not repeated in their type group.

    Raises :class:`TypeError` for a non-string version or a bad commit item
    and :class:`ValueError` for an empty version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    parsed = _as_parsed(commits)

    groups: dict[str, list[str]] = {key: [] for key in _SECTION_ORDER}
    for commit in parsed:
        if commit.breaking:
            description = commit.breaking_description or commit.subject or ""
            scope = f"**{commit.scope}:** " if commit.scope else ""
            groups["breaking"].append(f"- {scope}{description}")
        elif commit.conventional and commit.type == "feat":
            groups["feature"].append(_format_entry(commit))
        elif commit.conventional and commit.type in _FIX_TYPES:
            groups["fix"].append(_format_entry(commit))
        else:
            if commit.conventional:
                line_subject = commit.subject or ""
            else:
                line_subject = (commit.message.strip().split("\n", 1)[0]).strip()
            groups["other"].append(_format_entry_text(line_subject, commit))

    lines = [f"## {version.strip()}", ""]
    for key in _SECTION_ORDER:
        if not groups[key]:
            continue
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _format_entry_text(subject: str, commit: ParsedCommit) -> str:
    short = commit.sha[:7] if commit.sha else ""
    suffix = f" ({short})" if short else ""
    return f"- {subject}{suffix}"


def build_changelog(
    base: str, commits: Iterable[Commit | ParsedCommit]
) -> dict[str, str]:
    """Compute the next version after ``base`` and render its release notes.

    Returns ``{"version": <next version>, "notes": <Markdown>}``.  Raises the
    same errors as :func:`next_version` and :func:`render_release_notes`.
    """
    items = _as_parsed(commits)
    version = next_version(base, items)
    return {"version": version, "notes": render_release_notes(version, items)}
