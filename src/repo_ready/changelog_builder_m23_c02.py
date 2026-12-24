"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/en/v1.0.0/>`_ parts: type, optional
scope, the ``!`` breaking marker, subject, body and trailing footers
(including ``BREAKING CHANGE:``/``BREAKING-CHANGE:``).  Messages whose header
does not follow the convention are still returned, flagged with
``conventional=False``, so they can be reported as "other changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps
  PATCH, and every other commit leaves the version alone;
- while MAJOR is ``0`` the public API is unstable, so every bump shifts down
  one level: a breaking change bumps MINOR and a ``feat`` bumps PATCH;
- if no commit warrants a release, the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into "Breaking Changes",
"Features", "Bug Fixes" and "Other Changes" (in that order, empty groups
omitted).  Entries within a group are sorted, so the output depends only on
the set of commits and not on the order they were supplied in.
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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n")

_BREAKING, _FEATURES, _FIXES, _OTHER = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)
_SECTION_ORDER = (_BREAKING, _FEATURES, _FIXES, _OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, in
    which case ``subject`` is the first line of the message.  ``footers``
    keeps ``(token, value)`` pairs in message order.  ``breaking_description``
    is the ``BREAKING CHANGE`` footer text, or the subject when the breaking
    change is only signalled by ``!``; it is ``None`` for non-breaking commits.
    """

    type: str | None
    scope: str | None
    subject: str
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message is empty")
    header, _, rest = text.partition("\n")
    header = header.strip()
    rest = rest.strip("\n")

    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    subject = match.group("subject").strip() if match else ""
    if match is None or not subject or (scope is not None and not scope.strip()):
        return ConventionalCommit(type=None, scope=None, subject=header, body=rest)

    body, footers = _split_footers(rest)
    breaking_footer = next(
        (value for token, value in footers if token in _BREAKING_TOKENS), None
    )
    breaking = bool(match.group("bang")) or breaking_footer is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=subject,
        body=body,
        footers=footers,
        breaking=breaking,
        breaking_description=(breaking_footer or subject) if breaking else None,
    )


def _split_footers(rest: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Split the text after the header into body and trailing footers.

    The footer block is the last paragraph when its first line is a footer;
    lines that are not footers continue the previous footer's value.
    """
    if not rest:
        return "", ()
    paragraphs = _PARAGRAPH_SPLIT_RE.split(rest)
    lines = paragraphs[-1].split("\n")
    if not _FOOTER_RE.match(lines[0]):
        return rest.strip(), ()

    footers: list[list[str]] = []
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer:
            footers.append([footer.group("token"), footer.group("value").strip()])
        else:
            footers[-1][1] = f"{footers[-1][1]}\n{line.strip()}".strip()
    body = "\n\n".join(paragraphs[:-1]).strip()
    return body, tuple((token, value) for token, value in footers)


def _coerce(commit: str | ConventionalCommit) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version {base!r}; expected MAJOR.MINOR.PATCH")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = [_coerce(commit) for commit in commits]
    if any(commit.breaking for commit in parsed):
        level = 0
    elif any(commit.type == "feat" for commit in parsed):
        level = 1
    elif any(commit.type == "fix" for commit in parsed):
        level = 2
    else:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        level = min(level + 1, 2)
    if level == 0:
        return f"{major + 1}.0.0"
    if level == 1:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _BREAKING
    if commit.type == "feat":
        return _FEATURES
    if commit.type == "fix":
        return _FIXES
    return _OTHER


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == _BREAKING:
        text = commit.breaking_description or commit.subject
        label = commit.scope
    elif section == _OTHER:
        text = commit.subject
        label = commit.type
        if commit.type is not None and commit.scope is not None:
            label = f"{commit.type}({commit.scope})"
    else:
        text = commit.subject
        label = commit.scope
    text = " ".join(text.split())
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes"; ``feat`` and
    ``fix`` commits under "Features" and "Bug Fixes"; everything else,
    including non-conventional messages, under "Other Changes".
    """
    groups: dict[str, set[str]] = {name: set() for name in _SECTION_ORDER}
    for commit in map(_coerce, commits):
        section = _section(commit)
        groups[section].add(_entry(commit, section))

    heading = f"## {version}" if date is None else f"## {version} ({date})"
    lines = [heading]
    for name in _SECTION_ORDER:
        if groups[name]:
            lines.extend(["", f"### {name}", ""])
            lines.extend(sorted(groups[name]))
    if len(lines) == 1:
        lines.extend(["", "No changes."])
    return "\n".join(lines) + "\n"
