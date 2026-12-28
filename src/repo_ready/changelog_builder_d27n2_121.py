"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` splits one commit message into type, optional scope,
  breaking flag (``!`` marker or ``BREAKING CHANGE`` / ``BREAKING-CHANGE``
  footer), subject and footers.  Messages that do not follow the convention
  are returned with ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list, including the pre-1.0 (``0.x``) rules.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ParsedCommit",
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
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Output groups in rendering order.
_GROUP_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased type / scope as written (type is
    lower-cased for comparison; scope keeps its original text).  For
    non-conventional messages ``type`` and ``scope`` are ``None`` and
    ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _split_footers(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    The trailing paragraph is a footer block when its first line looks like
    a footer (``Token: value`` or ``Token #value``).  Continuation lines of a
    footer are appended to its value.
    """
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    start = end
    while start > 0 and lines[start - 1].strip():
        start -= 1
    paragraph = lines[start:end]
    if not paragraph or not _FOOTER_RE.match(paragraph[0].strip()):
        return list(lines[:end]), []

    footers: list[tuple[str, str]] = []
    for line in paragraph:
        m = _FOOTER_RE.match(line.strip())
        if m:
            footers.append((m.group("token"), m.group("value").strip()))
        else:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
    body = list(lines[:start])
    while body and not body[-1].strip():
        body.pop()
    return body, footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits spec."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()

    m = _HEADER_RE.match(header)
    body_lines, footers = _split_footers(lines[1:])
    if not m:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body="\n".join(body_lines).strip(),
            footers=tuple(footers),
        )

    notes = tuple(v for t, v in footers if _BREAKING_TOKEN_RE.match(t))
    scope = m.group("scope")
    scope = scope.strip() if scope is not None else None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=m.group("type").lower(),
        scope=scope or None,
        subject=m.group("subject").strip(),
        breaking=bool(m.group("bang")) or bool(notes),
        breaking_notes=notes,
        body="\n".join(body_lines).strip(),
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    m = _VERSION_RE.match(version.strip())
    if not m:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(m.group("major")), int(m.group("minor")), int(m.group("patch"))


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the next SemVer version for ``base`` given ``commits``.

    Rules:

    - any breaking change: major bump (``1.2.3`` -> ``2.0.0``); while the
      major version is ``0`` a breaking change bumps the minor instead
      (``0.2.3`` -> ``0.3.0``);
    - otherwise any ``feat``: minor bump (``1.2.3`` -> ``1.3.0``); while the
      major version is ``0`` a feature bumps the patch (``0.2.3`` -> ``0.2.4``);
    - otherwise any ``fix``: patch bump (``1.2.3`` -> ``1.2.4``), also for
      ``0.x`` versions;
    - otherwise (other types, non-conventional messages) no bump; with no
      releasable commits the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base)
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]

    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        if major == 0:
            return f"0.{minor}.{patch + 1}"
        return f"{major}.{minor + 1}.0"
    if any(c.type == "fix" for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ParsedCommit],
    date: str | None = None,
) -> str:
    """Render deterministic grouped Markdown release notes.

    Each commit appears once, in its first matching group (breaking changes
    take precedence over their type).  Within a group, entries are sorted by
    text so the output does not depend on the input order.  Empty groups are
    omitted.  ``date`` (e.g. ``2024-01-31``) is appended to the heading when
    given.
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    buckets: dict[str, list[str]] = {key: [] for key, _ in _GROUP_TITLES}
    for commit in parsed:
        buckets[_group_of(commit)].append(_entry(commit))

    heading = f"## {version.strip()}"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    for key, title in _GROUP_TITLES:
        entries = sorted(buckets[key])
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(entries)
        out.append("")
    if len(out) == 2:
        out.append("_No notable changes._")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
