"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns a commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the Conventional Commits header
  shape are returned with ``conventional=False`` instead of raising.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.  Pre-1.0
  projects (``0.x``) follow the usual convention: breaking changes bump the
  minor version, features and fixes bump the patch version.
- :func:`render_release_notes` produces grouped Markdown release notes in the
  fixed order: breaking changes, features, bug fixes, other changes.

All functions are pure and deterministic: the same input always produces the
same output, and no clock or environment is consulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Literal

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?P<sep>: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_TITLES = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)

BumpLevel = Literal["none", "patch", "minor", "major"]


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type``, ``scope`` and ``breaking_description`` are ``None`` when absent;
    for non-conventional messages ``type`` is ``None`` and ``subject`` is the
    first line of the message, stripped.
    """

    raw: str
    subject: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message according to the Conventional Commits 1.0.0 shape."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(raw=message, subject=header, conventional=False)

    rest = lines[1:]
    body_lines: list[str] = []
    footers: list[tuple[str, list[str]]] = []
    in_footers = False
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer and (in_footers or (body_lines and body_lines[-1] == "")):
            in_footers = True
            footers.append((footer.group("token"), [footer.group("value").strip()]))
        elif in_footers and footers:
            # Continuation of a multi-line footer value.
            if line.strip():
                footers[-1][1].append(line.strip())
        else:
            body_lines.append(line)

    body = "\n".join(body_lines).strip()
    parsed_footers = tuple((token, " ".join(v for v in values if v)) for token, values in footers)
    breaking_descriptions = [
        value for token, value in parsed_footers if token in _BREAKING_TOKENS
    ]
    breaking = bool(match.group("bang")) or bool(breaking_descriptions)
    breaking_description = None
    if breaking_descriptions:
        breaking_description = breaking_descriptions[0] or None

    return ParsedCommit(
        raw=message,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope").strip() if match.group("scope") else None,
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=parsed_footers,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a strict ``[v]MAJOR.MINOR.PATCH`` version into integers."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit | str], base_version: str | None = None) -> BumpLevel:
    """Return the SemVer bump level implied by ``commits``.

    Strings are parsed with :func:`parse_commit`.  When ``base_version`` is a
    pre-1.0 version (``0.x.y``) the bump is shifted down one level: breaking
    changes produce a minor bump and features/fixes produce a patch bump.
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    pre_1_0 = base_version is not None and parse_version(base_version)[0] == 0

    if any(c.breaking for c in parsed):
        return "minor" if pre_1_0 else "major"
    if any(c.type == "feat" for c in parsed):
        return "patch" if pre_1_0 else "minor"
    if any(c.type == "fix" for c in parsed):
        return "patch"
    return "none"


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    When no commit warrants a release the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    commits: Iterable[ParsedCommit | str],
    version: str | None = None,
) -> str:
    """Render grouped Markdown release notes.

    Each commit appears once, in the first matching section: breaking changes
    (``!`` or ``BREAKING CHANGE`` footer), features, bug fixes, then other
    changes (other conventional types and non-conventional messages).  Empty
    sections are omitted and commit order within a section is preserved.
    """
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    buckets: dict[str, list[str]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in parsed:
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            buckets["breaking"].append(_entry(commit, text))
        elif commit.type == "feat":
            buckets["feat"].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            buckets["fix"].append(_entry(commit, commit.subject))
        else:
            buckets["other"].append(_entry(commit, commit.subject))

    out: list[str] = []
    if version is not None:
        out.append(f"## {version}")
    for key, title in _SECTION_TITLES:
        if not buckets[key]:
            continue
        if out:
            out.append("")
        out.append(f"### {title}")
        out.append("")
        out.extend(buckets[key])
    return "\n".join(out) + "\n" if out else ""
