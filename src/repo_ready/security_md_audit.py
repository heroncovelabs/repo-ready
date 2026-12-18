"""Audit a repository's ``SECURITY.md`` vulnerability-disclosure policy.

The policy is looked up where GitHub recognises it: ``SECURITY.md`` at the
repository root, then in ``.github/``, then in ``docs/`` (first match wins).
Four checks are made:

- the policy file is present;
- it has a supported-versions table: a Markdown table (header row followed by
  a ``|---|`` separator row) with a header cell mentioning ``version``. The
  first-column value of every data row is reported;
- it names a disclosure contact channel: an email address, or a link to a
  private reporting service (GitHub security advisories, HackerOne, ...);
- it declares a response SLA: a numeric duration such as ``within 48 hours``
  or ``5 business days`` on a line that talks about responding, acknowledging
  or triaging reports.

Lines inside fenced code blocks are ignored. Only the Python standard library
is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

__all__ = ["CONTACT_URL_MARKERS", "SECURITY_MD_LOCATIONS", "audit_security_policy"]

# Candidate locations in lookup order, relative to the repository root.
SECURITY_MD_LOCATIONS: tuple[str, ...] = ("SECURITY.md", ".github/SECURITY.md", "docs/SECURITY.md")

# Lower-cased URL substrings that identify a private vulnerability-reporting channel.
CONTACT_URL_MARKERS: tuple[str, ...] = (
    "bugcrowd.com",
    "hackerone.com",
    "huntr.com",
    "intigriti.com",
    "security/advisories",
)

_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?$")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_URL = re.compile(r"https?://[^\s<>()\[\]\"']+")
_DURATION = re.compile(
    r"\b\d+(?:\s*(?:-|to)\s*\d+)?[\s-]*(?:(?:business|working|calendar)\s+)?(?:hours?|days?|weeks?)\b",
    re.IGNORECASE,
)
_RESPONSE_WORDS = re.compile(r"\b(?:respon\w*|acknowledg\w*|repl\w*|triag\w*)", re.IGNORECASE)


def _find_policy(root: Path) -> Path | None:
    for location in SECURITY_MD_LOCATIONS:
        path = root / location
        if path.is_file():
            return path
    return None


def _prose_lines(text: str) -> Iterator[str]:
    """Yield the lines of ``text`` that are outside fenced code blocks."""
    fence: str | None = None
    for line in text.splitlines():
        match = _FENCE.match(line)
        if match:
            if fence is None:
                fence = match.group(1)
            elif match.group(1) == fence:
                fence = None
            continue
        if fence is None:
            yield line


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [cell.strip() for cell in row.split("|")]


def _supported_versions(lines: list[str]) -> list[str] | None:
    """Return first-column values of the first version table, or ``None`` without one."""
    for index in range(len(lines) - 1):
        header, separator = lines[index].strip(), lines[index + 1].strip()
        if "|" not in header or "|" not in separator or not _TABLE_SEPARATOR.match(separator):
            continue
        if not any("version" in cell.lower() for cell in _cells(header)):
            continue
        versions = []
        for row in lines[index + 2 :]:
            if "|" not in row:
                break
            first = _cells(row)[0]
            if first:
                versions.append(first)
        return versions
    return None


def _contacts(lines: list[str]) -> list[str]:
    found: set[str] = set()
    for line in lines:
        found.update(email.lower() for email in _EMAIL.findall(line))
        for url in _URL.findall(line):
            url = url.rstrip(".,;:")
            if any(marker in url.lower() for marker in CONTACT_URL_MARKERS):
                found.add(url)
    return sorted(found)


def _response_slas(lines: list[str]) -> list[str]:
    slas: list[str] = []
    for line in lines:
        if _RESPONSE_WORDS.search(line):
            slas.extend(" ".join(match.split()) for match in _DURATION.findall(line))
    return slas


def audit_security_policy(root: str | Path) -> dict:
    """Audit the ``SECURITY.md`` policy of the repository at ``root``.

    Returns a dict with:

    - ``security_md_present``: whether a ``SECURITY.md`` was found
    - ``path``: its POSIX path relative to ``root``, or ``None``
    - ``has_supported_versions_table``: whether a supported-versions table exists
    - ``supported_versions``: first-column values of that table's data rows
    - ``contacts``: sorted, de-duplicated emails (lower-cased) and reporting URLs
    - ``has_contact``: whether at least one contact channel was found
    - ``response_slas``: declared response durations in file order
    - ``has_response_sla``: whether at least one response duration was found
    - ``missing``: names of the failed checks, in check order
    - ``ok``: true when every check passed
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    path = _find_policy(root)
    text = path.read_text(encoding="utf-8", errors="replace") if path else ""
    lines = list(_prose_lines(text))

    versions = _supported_versions(lines)
    contacts = _contacts(lines)
    slas = _response_slas(lines)

    checks = {
        "security_md": path is not None,
        "supported_versions_table": versions is not None,
        "contact": bool(contacts),
        "response_sla": bool(slas),
    }
    missing = [name for name, passed in checks.items() if not passed]

    return {
        "security_md_present": path is not None,
        "path": path.relative_to(root).as_posix() if path else None,
        "has_supported_versions_table": versions is not None,
        "supported_versions": versions or [],
        "contacts": contacts,
        "has_contact": bool(contacts),
        "response_slas": slas,
        "has_response_sla": bool(slas),
        "missing": missing,
        "ok": not missing,
    }
