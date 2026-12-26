"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject, body and footers).  Messages that do not follow the Conventional
  Commits header form are returned with ``conventional=False`` and never
  count as breaking, feature or fix commits.
- :func:`determine_bump` maps a commit list to ``"major"``, ``"minor"``,
  ``"patch"`` or ``None``.
- :func:`next_version` applies the bump to a base ``MAJOR.MINOR.PATCH``
  version.  Pre-1.0 (``0.x``) versions follow the usual convention: a breaking
  change bumps the minor component (and resets patch), while features and
  fixes bump the patch component.
- :func:`render_release_notes` renders grouped Markdown in a fixed order:
  breaking changes, features, bug fixes, then other changes.

Everything is pure and deterministic: the same inputs always produce the same
output, and entries inside a section are sorted by scope, description and raw
subject.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)(?P<value>.*)$")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``subject`` then holds the first line of the message.  ``type`` is
    lower-cased; ``scope`` and ``subject`` are kept as written.
    """

    raw: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    subject: str = ""
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message.

    A message is conventional when its first line matches
    ``type[(scope)][!]: description``.  A breaking change is flagged either by
    the ``!`` marker in the header or by a ``BREAKING CHANGE:`` /
    ``BREAKING-CHANGE:`` footer in the trailing footer block.  Footers are the
    last blank-line separated paragraph when its first line looks like a
    ``Token: value`` or ``Token #value`` line.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, conventional=False, subject=header)

    rest = "\n".join(lines[1:]).strip("\n")
    paragraphs = [p for p in re.split(r"\n[ \t]*\n", rest) if p.strip()] if rest else []

    footers: list[tuple[str, str]] = []
    if paragraphs and _FOOTER_RE.match(paragraphs[-1].split("\n", 1)[0]):
        footers = _parse_footers(paragraphs.pop())
    body = "\n\n".join(p.strip("\n") for p in paragraphs).strip()

    breaking_values = [value for token, value in footers if token == "BREAKING CHANGE"]
    breaking = bool(match.group("bang")) or bool(breaking_values)
    breaking_description = breaking_values[0] if breaking_values else None

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("description").strip(),
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=tuple(footers),
    )


def _parse_footers(block: str) -> list[tuple[str, str]]:
    footers: list[tuple[str, str]] = []
    for line in block.split("\n"):
        match = _FOOTER_RE.match(line)
        if match is not None:
            token = match.group("token")
            if token.upper().replace("-", " ") == "BREAKING CHANGE":
                token = "BREAKING CHANGE"
            footers.append((token, match.group("value").strip()))
        elif footers:
            # Continuation line of a multi-line footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return footers


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse several commit messages, preserving input order."""
    return [parse_commit(message) for message in messages]


def determine_bump(commits: Iterable[ParsedCommit]) -> str | None:
    """Return the highest SemVer bump implied by ``commits``.

    Breaking commits give ``"major"``, ``feat`` gives ``"minor"``, ``fix`` gives
    ``"patch"``.  Other types and non-conventional commits do not trigger a
    release, so the result is ``None`` when nothing is releasable.
    """
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            candidate = None
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ParsedCommit]) -> str | None:
    """Return the next version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix; the
    result never has the prefix.  Returns ``None`` when no commit warrants a
    release.

    For ``0.x`` versions (pre-1.0): a breaking change bumps the minor
    component and resets patch (``0.2.3 -> 0.3.0``); a feature or fix bumps
    patch (``0.2.3 -> 0.2.4``).  For ``>= 1.0`` the usual major/minor/patch
    rules apply.
    """
    match = _SEMVER_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = determine_bump(commits)
    if level is None:
        return None

    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ParsedCommit, section: str) -> str:
    if not commit.conventional:
        return commit.subject
    if section == "other":
        # Other types keep their type visible, e.g. "chore(ci): tidy".
        prefix = commit.type if not commit.scope else f"{commit.type}({commit.scope})"
        return f"{prefix}: {commit.subject}"
    if commit.scope:
        return f"**{commit.scope}:** {commit.subject}"
    return commit.subject


def _sort_key(commit: ParsedCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.raw)


def render_release_notes(
    commits: Iterable[ParsedCommit],
    version: str,
    release_date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears once, in the first matching section: breaking changes,
    then features, then fixes, then other changes (every other type and every
    non-conventional message).  Empty sections are omitted.  The heading is
    ``## <version>`` with `` - <release_date>`` appended when given.
    """
    buckets: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if commit.breaking:
            key = "breaking"
        elif commit.type == "feat":
            key = "feat"
        elif commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        buckets[key].append(commit)

    heading = f"## {version.strip()}"
    if release_date:
        heading += f" - {release_date.strip()}"
    lines = [heading, ""]
    for key, title in _SECTIONS:
        items = sorted(buckets[key], key=_sort_key)
        if not items:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(f"- {_entry(item, key)}" for item in items)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
