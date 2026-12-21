"""Rank repository files by recent commit frequency and line-change churn.

``rankChurnHotspots(log_text, ...)`` is a pure, standard-library analysis of
``git log --numstat`` text the caller already captured from a public repo or
a private repo; no git process is run and no file is read.

Input
-----
The text of ``git log --numstat`` in its default layout::

    commit 4f2a9c1
    Author: The Ormas team <team@example.invalid>
    Date:   Mon Jan 1 12:00:00 2024 +0000

        Tighten Graded checks

    10\t2\tsrc/app.py
    -\t-\tassets/logo.png

* ``commit <hash>`` starts a commit; the hash must be hexadecimal.
* ``Key: value`` lines after it are headers.  ``Date:`` is parsed either in
  git's default layout (``Mon Jan 1 12:00:00 2024 +0000``) or as ISO 8601
  with an offset (``--date=iso-strict``); other headers are ignored.
* Lines indented by whitespace are commit message lines and are ignored, as
  are blank lines.
* ``added<TAB>deleted<TAB>path`` lines are numstat entries.  ``-`` counts
  (binary files) add no lines.  Renames written as ``old => new`` or
  ``dir/{old => new}/file`` are credited to the new path.

Recency
-------
When ``window_days`` is given, only commits dated at or after
``now - window_days`` count; ``now`` must then be a timezone-aware
``datetime`` and every commit must carry a ``Date:`` header.  There is no
implicit clock, so results are deterministic.

Output
------
One :class:`ChurnHotspot` per touched file, ordered by commit count
(descending), then churn (added plus deleted lines, descending), then path,
with 1-based ranks.  ``limit`` keeps only the first ``limit`` entries.  A file
listed twice in one commit counts as one commit but both entries' lines.

Errors
------
``TypeError`` when ``log_text`` is not a string, ``now`` is not a
``datetime`` or ``window_days`` / ``limit`` is not an ``int``.
``ValueError`` for a malformed commit, date or numstat line, a numstat line
before any commit, a non-positive ``window_days``, a negative ``limit``, a
naive ``now`` or a missing ``now`` / ``Date:`` while a window is set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

__all__ = ["ChurnHotspot", "rankChurnHotspots"]

_COMMIT = re.compile(r"commit ([0-9a-fA-F]+)(?:\s.*)?")
_HEADER = re.compile(r"([A-Za-z][A-Za-z0-9-]*):(.*)")
_NUMSTAT = re.compile(r"(\d+|-)\t(\d+|-)\t(.+)")
_BRACE_RENAME = re.compile(r"(.*)\{(.*) => (.*)\}(.*)")
_GIT_DEFAULT_DATE = "%a %b %d %H:%M:%S %Y %z"


@dataclass(frozen=True)
class ChurnHotspot:
    """Commit frequency and line churn of one file, with its rank."""

    rank: int
    path: str
    commits: int
    lines_added: int
    lines_deleted: int

    @property
    def churn(self) -> int:
        """Total changed lines: added plus deleted."""
        return self.lines_added + self.lines_deleted

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "path": self.path,
            "commits": self.commits,
            "lines_added": self.lines_added,
            "lines_deleted": self.lines_deleted,
            "churn": self.churn,
        }


@dataclass
class _Commit:
    line_number: int
    date: datetime | None = None
    changes: list[tuple[str, int, int]] = field(default_factory=list)


@dataclass
class _Totals:
    commits: int = 0
    lines_added: int = 0
    lines_deleted: int = 0


def _parse_date(value: str, line_number: int) -> datetime:
    text = " ".join(value.split())
    for parse in (
        lambda raw: datetime.strptime(raw, _GIT_DEFAULT_DATE),
        datetime.fromisoformat,
    ):
        try:
            parsed = parse(text)
        except ValueError:
            continue
        if parsed.tzinfo is not None:
            return parsed
    raise ValueError(f"line {line_number}: unparseable or offset-less date {value.strip()!r}")


def _resolve_path(raw: str, line_number: int) -> str:
    path = raw
    braced = _BRACE_RENAME.fullmatch(path)
    if braced:
        prefix, _old, new, suffix = braced.groups()
        path = (prefix + new + suffix).replace("//", "/")
    elif " => " in path:
        path = path.split(" => ", 1)[1]
    path = path.strip()
    if not path:
        raise ValueError(f"line {line_number}: numstat entry has an empty path")
    return path


def _count(value: str) -> int:
    return 0 if value == "-" else int(value)


def _parse_log(log_text: str) -> list[_Commit]:
    commits: list[_Commit] = []
    for line_number, line in enumerate(log_text.splitlines(), start=1):
        if not line.strip() or line[0] in " \t":
            continue
        if line.startswith("commit"):
            if not _COMMIT.fullmatch(line.rstrip()):
                raise ValueError(f"line {line_number}: malformed commit line {line!r}")
            commits.append(_Commit(line_number))
            continue
        numstat = _NUMSTAT.fullmatch(line.rstrip("\r\n"))
        header = None if numstat else _HEADER.fullmatch(line)
        if numstat is None and header is None:
            raise ValueError(f"line {line_number}: unrecognized log line {line!r}")
        if not commits:
            raise ValueError(f"line {line_number}: entry appears before any commit line")
        current = commits[-1]
        if header is not None:
            if header.group(1).lower() == "date":
                current.date = _parse_date(header.group(2), line_number)
            continue
        added, deleted, raw_path = numstat.groups()
        current.changes.append(
            (_resolve_path(raw_path, line_number), _count(added), _count(deleted))
        )
    return commits


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def rankChurnHotspots(
    log_text: str,
    *,
    now: datetime | None = None,
    window_days: int | None = None,
    limit: int | None = None,
) -> list[ChurnHotspot]:
    """Rank files in ``git log --numstat`` text by commits, then churn."""
    if not isinstance(log_text, str):
        raise TypeError(f"log_text must be a str, got {type(log_text).__name__}")
    if now is not None:
        if not isinstance(now, datetime):
            raise TypeError(f"now must be a datetime, got {type(now).__name__}")
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
    cutoff: datetime | None = None
    if window_days is not None:
        if _check_int("window_days", window_days) <= 0:
            raise ValueError("window_days must be positive")
        if now is None:
            raise ValueError("now is required when window_days is set")
        cutoff = now - timedelta(days=window_days)
    if limit is not None and _check_int("limit", limit) < 0:
        raise ValueError("limit must not be negative")

    totals: dict[str, _Totals] = {}
    for commit in _parse_log(log_text):
        if cutoff is not None:
            if commit.date is None:
                raise ValueError(f"line {commit.line_number}: commit has no Date header")
            if commit.date < cutoff:
                continue
        touched: set[str] = set()
        for path, added, deleted in commit.changes:
            entry = totals.setdefault(path, _Totals())
            entry.lines_added += added
            entry.lines_deleted += deleted
            if path not in touched:
                touched.add(path)
                entry.commits += 1

    ordered = sorted(
        totals.items(),
        key=lambda item: (
            -item[1].commits,
            -(item[1].lines_added + item[1].lines_deleted),
            item[0],
        ),
    )
    if limit is not None:
        ordered = ordered[:limit]
    return [
        ChurnHotspot(
            rank=index,
            path=path,
            commits=entry.commits,
            lines_added=entry.lines_added,
            lines_deleted=entry.lines_deleted,
        )
        for index, (path, entry) in enumerate(ordered, start=1)
    ]
