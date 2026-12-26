"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers,
  subject and body).  Messages that do not follow the convention are returned
  with ``conventional=False`` instead of raising.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.  Breaking
  changes bump the major version, features bump the minor version and fixes
  bump the patch version.  While the major version is ``0`` (pre-1.0) the
  mapping is shifted so that breaking changes bump the minor version and
  features and fixes bump the patch version, and nothing ever moves to
  ``1.0.0`` automatically.  Non-conventional commits never trigger a bump.
- :func:`render_release_notes` renders grouped Markdown release notes ordered
  as Breaking Changes, Features, Fixes and Other Changes.  Output depends only
  on its inputs: commits keep their input order inside each group and no
  date is emitted unless one is supplied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "Footer",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: subject`` on the first line of a commit message.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
# ``Token: value`` or ``Token #value`` footer lines.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?::[ \t]*|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

TYPE_FEAT = "feat"
TYPE_FIX = "fix"
_BUMP_NONE = None
_BUMP_PATCH = "patch"
_BUMP_MINOR = "minor"
_BUMP_MAJOR = "major"
_BUMP_ORDER = {_BUMP_NONE: 0, _BUMP_PATCH: 1, _BUMP_MINOR: 2, _BUMP_MAJOR: 3}


@dataclass(frozen=True)
class Footer:
    """A git-trailer style footer such as ``Refs: #12``."""

    token: str
    value: str


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, in
    which case ``subject`` is the whole first line.  ``breaking`` is true when
    the header has a ``!`` marker or a ``BREAKING CHANGE`` footer exists;
    ``breaking_notes`` holds the values of those footers.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[Footer, ...] = field(default=())


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.  Never raises for malformed input."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body="\n".join(lines[1:]).strip("\n"),
        )

    paragraphs = _split_paragraphs(lines[1:])
    footers: tuple[Footer, ...] = ()
    body_paragraphs = [p for _, p in paragraphs]
    # A footer block must follow the header after a blank line, so the last
    # paragraph only counts when it does not start directly under the header.
    if paragraphs:
        start, last = paragraphs[-1]
        if start > 0 and _FOOTER_RE.match(last[0]):
            footers = _parse_footers(last)
            body_paragraphs = body_paragraphs[:-1]
    notes = tuple(f.value for f in footers if f.token in _BREAKING_TOKENS)
    bang = match.group("bang") is not None
    body = "\n\n".join("\n".join(p) for p in body_paragraphs)

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject"),
        breaking=bang or bool(notes),
        breaking_notes=notes,
        body=body,
        footers=footers,
    )


def _split_paragraphs(lines: Sequence[str]) -> list[tuple[int, list[str]]]:
    """Split into ``(start_index, lines)`` blocks separated by blank lines."""
    paragraphs: list[tuple[int, list[str]]] = []
    current: list[str] = []
    start = 0
    for index, line in enumerate(lines):
        if line.strip() == "":
            if current:
                paragraphs.append((start, current))
                current = []
        else:
            if not current:
                start = index
            current.append(line.rstrip())
    if current:
        paragraphs.append((start, current))
    return paragraphs


def _parse_footers(paragraph: Sequence[str]) -> tuple[Footer, ...]:
    footers: list[tuple[str, list[str]]] = []
    for line in paragraph:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), [match.group("value").strip()]))
        elif footers:
            # Continuation of a multi-line footer value.
            footers[-1][1].append(line.strip())
        else:
            return ()
    return tuple(
        Footer(token=token, value="\n".join(v for v in values).strip())
        for token, values in footers
    )


def _parse_base(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit | str]) -> str | None:
    """Return the strongest bump the commits call for: major, minor, patch or None.

    Strings are parsed with :func:`parse_commit`.  Non-conventional commits
    are ignored.  The result does not depend on the pre-1.0 rules; those are
    applied by :func:`next_version`.
    """
    level: str | None = _BUMP_NONE
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        if not parsed.conventional:
            continue
        if parsed.breaking:
            candidate = _BUMP_MAJOR
        elif parsed.type == TYPE_FEAT:
            candidate = _BUMP_MINOR
        elif parsed.type == TYPE_FIX:
            candidate = _BUMP_PATCH
        else:
            continue
        if _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> str | None:
    """Return the next version after ``base``, or ``None`` when nothing is releasable.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``.
    Pre-1.0 rules (``major == 0``):

    - breaking change  -> ``0.(minor+1).0``
    - feature or fix   -> ``0.minor.(patch+1)``
    - never reaches ``1.0.0`` on its own.
    """
    major, minor, patch = _parse_base(base)
    level = bump_level(commits)
    if level is None:
        return None
    if major == 0:
        if level == _BUMP_MAJOR:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == _BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if level == _BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


_SECTIONS = (
    "Breaking Changes",
    "Features",
    "Fixes",
    "Other Changes",
)


def _entry(commit: ParsedCommit) -> str:
    subject = commit.subject
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {subject}"
    return f"- {subject}"


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.conventional and commit.type == TYPE_FEAT:
        return "Features"
    if commit.conventional and commit.type == TYPE_FIX:
        return "Fixes"
    return "Other Changes"


def render_release_notes(
    version: str,
    commits: Iterable[ParsedCommit | str],
    date_iso: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, in the first matching group: breaking commits
    under *Breaking Changes*, then features, fixes, and everything else (other
    types and non-conventional messages) under *Other Changes*.  Empty groups
    are omitted.  ``date_iso`` (``YYYY-MM-DD``) is optional and is only added
    to the heading when given.
    """
    groups: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        groups[_section_for(parsed)].append(_entry(parsed))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date_iso:
        heading += f" - {date_iso}"
    out = [heading, ""]
    for name in _SECTIONS:
        if groups[name]:
            out.append(f"### {name}")
            out.append("")
            out.extend(groups[name])
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
