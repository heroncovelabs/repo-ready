"""Conventional Commits parser with a deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not follow the convention are kept as non-conventional
commits rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- for ``1.0.0`` and later, a breaking change bumps the major version, a
  ``feat`` bumps the minor version and a ``fix`` bumps the patch version;
- before ``1.0.0`` (``0.y.z``) every bump shifts down one level, because the
  public API is not yet stable: a breaking change bumps the minor version and
  a ``feat`` or ``fix`` bumps the patch version;
- other commits (``docs``, ``chore``, non-conventional, ...) do not bump.

``render_release_notes`` renders Markdown grouped as breaking changes,
features, bug fixes and other changes.  Entries inside each group are sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` when the header does not follow the convention; in
    that case ``subject`` holds the whole first line.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    The footer value continues over following non-blank lines until another
    footer token starts.
    """
    parts: list[str] | None = None
    for line in body:
        footer = _FOOTER_RE.match(line)
        if parts is None:
            if footer is not None and footer.group("token") in _BREAKING_TOKENS:
                parts = [footer.group("value").strip()]
        elif footer is not None or not line.strip():
            break
        else:
            parts.append(line.strip())
    if parts is None:
        return None
    return " ".join(part for part in parts if part) or None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` implied by ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.  Without bump-worthy commits the
    base version is returned unchanged.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(c) for c in _coerce(commits)), default=0)
    if major == 0 and level > _PATCH:
        level -= 1

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.type is not None:
        text = f"{commit.type}: {text}"
    line = f"- {text}"
    if section == "breaking" and commit.breaking_description:
        line += f"\n  - {commit.breaking_description}"
    return line


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes"; empty groups
    are omitted.
    """
    heading = f"## {version}" if date is None else f"## {version} - {date}"
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        groups[_section(commit)].append(commit)

    blocks = [heading]
    for key, title in _SECTIONS:
        entries = sorted(groups[key], key=lambda c: (c.scope or "", c.type or "", c.subject))
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(_entry(c, key) for c in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
