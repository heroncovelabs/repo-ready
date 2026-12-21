"""Rank file churn and co-change hotspots from a ``git log`` numstat stream.

Pure standard library.  :func:`rank_churn_hotspots` and
:func:`find_co_change_pairs` read the output of::

    git log --numstat --format=commit:%H

so the same stream feeds both views of a public repo or a private repo
history, and to a Graded job as well:

* :func:`rank_churn_hotspots` (:class:`ChurnReport`) reports every touched
  path with its commit count, added and deleted lines, total churn, and a
  ``recent`` flag for paths touched by one of the most recent commits; and
* :func:`find_co_change_pairs` (:class:`CoChangeReport`) reports pairs of
  files that are changed together -- tightly coupled files that should be
  modified together or decomposed.  Each pair carries the number of shared
  commits, the number of commits touching either file (the union), the
  Jaccard coupling ``support / union``, and a ``strength`` of
  ``support / (support + exclusive)`` that ranks pairs which move together
  above pairs that merely share a busy file.

The parser is deliberately tolerant so raw ``git log`` output can be passed in
directly.  A line starting with ``commit:`` opens a commit; the
``<insertions>\\t<deletions>\\t<path>`` numstat lines below it belong to that
commit; binary entries (``-`` counters) count as zero lines; every other line
-- blank lines, merge commits without a numstat body, notes -- is skipped.
Paths are normalized to repository-relative POSIX form (backslashes become
``/``, leading ``./`` is dropped); paths that are absolute, drive-qualified or
escape the repository are ignored.  A path counts at most once per commit, so
a rename or a repeated line cannot inflate its commit count.  Numstat lines
that appear before any ``commit:`` header are ignored.

Ranking is fully deterministic: entries are sorted by score descending and
then by path (or path pair) ascending, so equal scores fall back to lexical
order and the result never depends on input order.  No clocks, host paths or
environment values are read, so the same input always yields the same report.

:func:`render_churn_markdown` renders the ranked hotspots and tightly coupled
pairs as Markdown.  :func:`run_ranker_cli` prints the same report as text, JSON
or Markdown, and ``--format json`` writes exactly one parseable JSON document
to stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_CO_CHANGES",
    "DEFAULT_MAX_FILES",
    "DEFAULT_MAX_PAIRS",
    "DEFAULT_MIN_CO_CHANGES",
    "DEFAULT_MIN_COUPLING",
    "DEFAULT_RECENT_COMMITS",
    "ChurnReport",
    "CoChangePair",
    "CoChangeReport",
    "FileChurn",
    "find_co_change_pairs",
    "parse_numstat_log",
    "rank_churn_hotspots",
    "rank_file_churn_hotspots",
    "render_churn_markdown",
    "render_report_json",
    "render_report_text",
    "run_ranker_cli",
]

#: Default cap on the number of ranked churn entries returned.
DEFAULT_MAX_FILES = 20
#: Default minimum number of shared commits for a co-change pair to qualify.
DEFAULT_MIN_CO_CHANGES = 2
#: Default minimum Jaccard coupling for a co-change pair to qualify.
DEFAULT_MIN_COUPLING = 0.0
#: Default cap on the number of ranked co-change pairs returned.
DEFAULT_MAX_CO_CHANGES = 20
#: Alias of :data:`DEFAULT_MAX_CO_CHANGES` naming the pair cap explicitly.
DEFAULT_MAX_PAIRS = DEFAULT_MAX_CO_CHANGES
#: Default number of trailing commits that count as recent.
DEFAULT_RECENT_COMMITS = 10

_HEADER_PREFIX = "commit:"
_BINARY_COUNTERS = frozenset({"-"})
_INT_RE = re.compile(r"^\d+$")
_UNSAFE_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class FileChurn:
    """Churn statistics for one repository-relative path.

    ``commits`` is the number of distinct commits touching the path,
    ``added`` and ``deleted`` are the summed numstat line counts (never
    negative), ``churn`` is their sum, and ``recent`` marks paths touched by
    one of the most recent commits.  ``last_commit`` is the 0-based index of
    the newest commit that touched the path, counted from the start of the
    input stream.
    """

    path: str
    commits: int
    added: int
    deleted: int
    churn: int
    recent: bool
    last_commit: int


@dataclass(frozen=True)
class ChurnReport:
    """Ranked churn for one ``git log`` stream.

    ``files_touched`` counts every distinct path seen in the stream, while
    ``total_churn`` sums the churn of the ranked ``entries`` that were kept.
    ``recent_window`` is the number of trailing commits that counted as
    recent.
    """

    entries: tuple[FileChurn, ...]
    commits: int
    files_touched: int
    total_churn: int
    recent_window: int


@dataclass(frozen=True)
class CoChangePair:
    """Two paths changed together in ``support`` commits.

    ``union`` is the number of commits touching either path, ``jaccard`` is
    ``support / union`` and ``strength`` is ``support / (support + exclusive)``
    where ``exclusive`` counts commits touching exactly one of the two paths.
    ``commits_a`` and ``commits_b`` are the individual commit counts.
    """

    path_a: str
    path_b: str
    support: int
    union: int
    jaccard: float
    strength: float
    commits_a: int
    commits_b: int


@dataclass(frozen=True)
class CoChangeReport:
    """Ranked co-change pairs for one ``git log`` stream."""

    pairs: tuple[CoChangePair, ...]
    commits: int
    files_touched: int
    min_co_changes: int
    min_coupling: float


def _normalize_path(path: str) -> str | None:
    """Return ``path`` as a repository-relative POSIX path, or ``None``.

    Backslashes become ``/`` and empty or ``.`` segments are dropped.  Returns
    ``None`` for absolute paths, Windows drive prefixes and paths containing a
    ``..`` segment so callers can skip them.
    """
    text = path.strip().replace("\\", "/")
    if not text or text.startswith("/") or _UNSAFE_DRIVE_RE.match(text):
        return None
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def _parse_counter(token: str) -> int | None:
    """Return a numstat line counter as a non-negative int, or ``None``.

    ``-`` marks a binary entry and counts as zero added or deleted lines.
    """
    if token in _BINARY_COUNTERS:
        return 0
    if not _INT_RE.match(token):
        return None
    return int(token)


def _split_numstat(line: str) -> tuple[str, str, str] | None:
    """Split a numstat line into ``(added, deleted, path)`` tokens.

    Git separates the three columns with a tab; a single space is also
    accepted so hand-written fixtures and space-padded output parse too.  The
    path keeps any remaining spaces or tabs.
    """
    if "\t" in line:
        parts = line.split("\t", 2)
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    if " " in line:
        parts = line.split(None, 2)
        if len(parts) == 3:
            return parts[0], parts[1], parts[2].lstrip()
    return None


def _coerce_lines(commits: Iterable[str] | str) -> list[str]:
    """Flatten a log string or an iterable of log chunks into lines."""
    if isinstance(commits, str):
        return commits.splitlines()
    if isinstance(commits, (bytes, bytearray)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be a git log string or an iterable of strings")
    lines: list[str] = []
    for item in commits:
        if isinstance(item, str):
            lines.extend(item.splitlines())
    return lines


def parse_numstat_log(commits: Iterable[str] | str) -> list[dict[str, tuple[int, int]]]:
    """Parse ``git log --numstat --format=commit:%H`` output into per-commit maps.

    Returns one ``{path: (added, deleted)}`` mapping per commit, in input
    order.  A path counts once per commit with its first-seen counters, so a
    duplicated numstat line cannot inflate the totals.  Numstat lines that
    appear before any ``commit:`` header, counters that are not non-negative
    integers (``-`` counts as zero) and paths that are absolute,
    drive-qualified or escape the repository are ignored.  Commits with no
    usable numstat lines still appear as empty mappings, which keeps commit
    positions aligned with the input stream.
    """
    parsed: list[dict[str, tuple[int, int]]] = []
    current: dict[str, tuple[int, int]] | None = None
    for line in _coerce_lines(commits):
        if line.startswith(_HEADER_PREFIX):
            current = {}
            parsed.append(current)
            continue
        if current is None:
            continue
        tokens = _split_numstat(line)
        if tokens is None:
            continue
        added = _parse_counter(tokens[0])
        deleted = _parse_counter(tokens[1])
        if added is None or deleted is None:
            continue
        path = _normalize_path(tokens[2])
        if path is None or path in current:
            continue
        current[path] = (added, deleted)
    return parsed


def _checked_limit(value: object, name: str) -> int:
    """Validate that ``value`` is an integer of at least zero."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be at least 0")
    return value


def _checked_threshold(value: object, name: str) -> float:
    """Validate that ``value`` is a non-negative number, returning a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if value < 0:
        raise ValueError(f"{name} must be at least 0")
    return float(value)


def rank_churn_hotspots(
    commits: Iterable[str] | str,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    recent_commits: int = DEFAULT_RECENT_COMMITS,
) -> ChurnReport:
    """Rank files by churn from ``git log --numstat --format=commit:%H`` output.

    ``commits`` is the raw log text, or an iterable of its lines or chunks.
    Each path is reported once with its commit count, added and deleted lines,
    total churn and a ``recent`` flag for paths touched by one of the last
    ``recent_commits`` commits in the stream.  Entries are sorted by churn
    descending, then commits descending, then path ascending; at most
    ``max_files`` entries are returned, and ``0`` returns none.

    Raises:
        TypeError: When ``max_files`` or ``recent_commits`` is not an integer.
        ValueError: When either argument is negative.
    """
    max_files = _checked_limit(max_files, "max_files")
    recent_commits = _checked_limit(recent_commits, "recent_commits")
    parsed = parse_numstat_log(commits)

    added_by_path: dict[str, int] = {}
    deleted_by_path: dict[str, int] = {}
    commits_by_path: dict[str, int] = {}
    last_commit_by_path: dict[str, int] = {}
    for index, files in enumerate(parsed):
        for path, (added, deleted) in files.items():
            commits_by_path[path] = commits_by_path.get(path, 0) + 1
            added_by_path[path] = added_by_path.get(path, 0) + added
            deleted_by_path[path] = deleted_by_path.get(path, 0) + deleted
            last_commit_by_path[path] = index
    total_commits = len(parsed)
    window_start = max(0, total_commits - recent_commits)

    entries = [
        FileChurn(
            path=path,
            commits=commits_by_path[path],
            added=added_by_path[path],
            deleted=deleted_by_path[path],
            churn=added_by_path[path] + deleted_by_path[path],
            recent=recent_commits > 0 and last_commit_by_path[path] >= window_start,
            last_commit=last_commit_by_path[path],
        )
        for path in commits_by_path
    ]
    entries.sort(key=lambda item: (-item.churn, -item.commits, item.path))
    entries = entries[:max_files]
    return ChurnReport(
        entries=tuple(entries),
        commits=total_commits,
        files_touched=len(commits_by_path),
        total_churn=sum(entry.churn for entry in entries),
        recent_window=recent_commits,
    )


def find_co_change_pairs(
    commits: Iterable[str] | str,
    *,
    min_co_changes: int = DEFAULT_MIN_CO_CHANGES,
    min_coupling: float = DEFAULT_MIN_COUPLING,
    max_pairs: int = DEFAULT_MAX_CO_CHANGES,
) -> CoChangeReport:
    """Rank pairs of files that are changed together in the same commits.

    A pair qualifies when it shares at least ``min_co_changes`` commits and its
    Jaccard coupling (shared commits divided by commits touching either file)
    is at least ``min_coupling``.  Pairs are sorted by ``strength`` descending,
    then Jaccard descending, then shared commits descending, then ``path_a``
    and ``path_b`` ascending; at most ``max_pairs`` pairs are returned, and
    ``0`` returns none.

    Raises:
        TypeError: When ``min_co_changes`` or ``max_pairs`` is not an integer,
            or ``min_coupling`` is not a number.
        ValueError: When any threshold is negative or ``min_coupling`` is
            greater than ``1``.
    """
    min_co_changes = _checked_limit(min_co_changes, "min_co_changes")
    max_pairs = _checked_limit(max_pairs, "max_pairs")
    min_coupling = _checked_threshold(min_coupling, "min_coupling")
    if min_coupling > 1.0:
        raise ValueError("min_coupling must be at most 1")
    parsed = parse_numstat_log(commits)

    file_commits: dict[str, int] = {}
    support: dict[tuple[str, str], int] = {}
    for files in parsed:
        paths = sorted(files)
        for path in paths:
            file_commits[path] = file_commits.get(path, 0) + 1
        for left in range(len(paths)):
            for right in range(left + 1, len(paths)):
                key = (paths[left], paths[right])
                support[key] = support.get(key, 0) + 1

    pairs: list[CoChangePair] = []
    for (path_a, path_b), shared in support.items():
        commits_a = file_commits[path_a]
        commits_b = file_commits[path_b]
        union = commits_a + commits_b - shared
        jaccard = shared / union if union else 0.0
        if shared < min_co_changes or jaccard < min_coupling:
            continue
        exclusive = union - shared
        strength = shared / (shared + exclusive) if shared + exclusive else 0.0
        pairs.append(
            CoChangePair(
                path_a=path_a,
                path_b=path_b,
                support=shared,
                union=union,
                jaccard=jaccard,
                strength=strength,
                commits_a=commits_a,
                commits_b=commits_b,
            )
        )
    pairs.sort(
        key=lambda pair: (
            -pair.strength,
            -pair.jaccard,
            -pair.support,
            pair.path_a,
            pair.path_b,
        )
    )
    pairs = pairs[:max_pairs]
    return CoChangeReport(
        pairs=tuple(pairs),
        commits=len(parsed),
        files_touched=len(file_commits),
        min_co_changes=min_co_changes,
        min_coupling=min_coupling,
    )


def _report_to_dict(report: ChurnReport) -> dict[str, Any]:
    """Return the JSON-friendly form of ``report``."""
    return {
        "commits": report.commits,
        "files_touched": report.files_touched,
        "total_churn": report.total_churn,
        "recent_window": report.recent_window,
        "entries": [
            {
                "path": entry.path,
                "commits": entry.commits,
                "added": entry.added,
                "deleted": entry.deleted,
                "churn": entry.churn,
                "recent": entry.recent,
                "last_commit": entry.last_commit,
            }
            for entry in report.entries
        ],
    }


def _co_change_to_dict(report: CoChangeReport) -> dict[str, Any]:
    """Return the JSON-friendly form of the co-change ``report``."""
    return {
        "commits": report.commits,
        "files_touched": report.files_touched,
        "min_co_changes": report.min_co_changes,
        "min_coupling": report.min_coupling,
        "pairs": [
            {
                "path_a": pair.path_a,
                "path_b": pair.path_b,
                "support": pair.support,
                "union": pair.union,
                "jaccard": round(pair.jaccard, 4),
                "strength": round(pair.strength, 4),
                "commits_a": pair.commits_a,
                "commits_b": pair.commits_b,
            }
            for pair in report.pairs
        ],
    }


def _validate_render_inputs(
    report: ChurnReport, co_changes: CoChangeReport | None
) -> None:
    if not isinstance(report, ChurnReport):
        raise TypeError("report must be a ChurnReport")
    if co_changes is not None and not isinstance(co_changes, CoChangeReport):
        raise TypeError("co_changes must be a CoChangeReport or None")


def render_report_json(
    report: ChurnReport,
    co_changes: CoChangeReport | None = None,
    *,
    graded: bool = False,
) -> str:
    """Render ``report`` and optional co-change pairs as one JSON document.

    ``graded`` adds a ``"mode": "Graded"`` label for a Graded job.

    Raises:
        TypeError: When ``report`` is not a :class:`ChurnReport` or
            ``co_changes`` is neither ``None`` nor a :class:`CoChangeReport`.
    """
    _validate_render_inputs(report, co_changes)
    payload: dict[str, Any] = {"churn": _report_to_dict(report)}
    if co_changes is not None:
        payload["co_change"] = _co_change_to_dict(co_changes)
    if graded:
        payload["mode"] = "Graded"
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_report_text(
    report: ChurnReport,
    co_changes: CoChangeReport | None = None,
    *,
    graded: bool = False,
) -> str:
    """Render ``report`` and optional co-change pairs as plain text.

    ``graded`` adds a ``Mode: Graded`` line for a Graded job.

    Raises:
        TypeError: When ``report`` is not a :class:`ChurnReport` or
            ``co_changes`` is neither ``None`` nor a :class:`CoChangeReport`.
    """
    _validate_render_inputs(report, co_changes)
    lines = [
        f"File churn hotspots ({report.commits} commit(s), "
        f"{report.files_touched} file(s) touched)"
    ]
    if graded:
        lines.append("Mode: Graded")
    for entry in report.entries:
        recent = " recent" if entry.recent else ""
        lines.append(
            f"  {entry.path}: churn {entry.churn} "
            f"({entry.added}+ / {entry.deleted}-, {entry.commits} commit(s){recent})"
        )
    if not report.entries:
        lines.append("  no file churn recorded")
    if co_changes is not None:
        lines += ["", f"Co-change hotspots ({len(co_changes.pairs)} pair(s))"]
        for pair in co_changes.pairs:
            lines.append(
                f"  {pair.path_a} + {pair.path_b}: {pair.support} shared commit(s), "
                f"jaccard {pair.jaccard:.2f}, strength {pair.strength:.2f}"
            )
        if not co_changes.pairs:
            lines.append("  no tightly coupled pairs recorded")
    return "\n".join(lines) + "\n"


def render_churn_markdown(
    report: ChurnReport,
    co_changes: CoChangeReport | None = None,
    *,
    graded: bool = False,
) -> str:
    """Render ``report`` and optional co-change pairs as Markdown.

    The output lists churn hotspots as a table, then the tightly coupled
    pairs that should be modified together or decomposed.  An empty report
    renders a short placeholder sentence instead of an empty table.
    ``graded`` adds a ``**Mode:** Graded`` line for a Graded job.

    Raises:
        TypeError: When ``report`` is not a :class:`ChurnReport` or
            ``co_changes`` is neither ``None`` nor a :class:`CoChangeReport`.
    """
    _validate_render_inputs(report, co_changes)

    lines = [
        "## File churn hotspots",
        "",
        f"**{report.commits} commit(s)**, **{report.files_touched} file(s)** touched, "
        f"total churn **{report.total_churn}** lines.",
        "",
    ]
    if graded:
        lines += ["**Mode:** Graded", ""]
    if report.entries:
        lines += [
            "| File | Commits | Added | Deleted | Churn | Recent |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for entry in report.entries:
            recent = "yes" if entry.recent else "no"
            lines.append(
                f"| `{entry.path}` | {entry.commits} | {entry.added} | {entry.deleted} "
                f"| {entry.churn} | {recent} |"
            )
    else:
        lines.append("No file churn recorded.")

    if co_changes is not None:
        lines += ["", "## Co-change hotspots", ""]
        if co_changes.pairs:
            lines += [
                "| Files | Shared commits | Union | Jaccard | Strength |",
                "| --- | --- | --- | --- | --- |",
            ]
            for pair in co_changes.pairs:
                lines.append(
                    f"| `{pair.path_a}` + `{pair.path_b}` | {pair.support} | {pair.union} "
                    f"| {pair.jaccard:.2f} | {pair.strength:.2f} |"
                )
        else:
            lines.append("No tightly coupled file pairs recorded.")
    return "\n".join(lines) + "\n"


def _non_negative_int(text: str) -> int:
    """argparse type for an integer of at least zero."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return value


def _unit_float(text: str) -> float:
    """argparse type for a number between 0 and 1 inclusive."""
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def run_ranker_cli(argv: Sequence[str] | None = None) -> int:
    """Run the hotspot ranker command line and return a process exit code.

    Reads the ``git log --numstat --format=commit:%H`` stream from the ``log``
    positional path or, when omitted, from standard input.  ``--format json``
    writes one JSON document to stdout; ``text`` and ``markdown`` write a
    human-readable report.  ``--graded`` labels the output for a Graded job.
    Returns ``0`` on success.
    """
    parser = argparse.ArgumentParser(
        prog="file_churn_hotspot_ranker",
        description="Rank file churn and co-change hotspots from a git log numstat stream.",
    )
    parser.add_argument("log", nargs="?", help="git log numstat file (default: stdin)")
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    parser.add_argument("--max-files", type=_non_negative_int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--recent-commits", type=_non_negative_int, default=DEFAULT_RECENT_COMMITS)
    parser.add_argument("--min-co-changes", type=_non_negative_int, default=DEFAULT_MIN_CO_CHANGES)
    parser.add_argument("--min-coupling", type=_unit_float, default=DEFAULT_MIN_COUPLING)
    parser.add_argument("--max-pairs", type=_non_negative_int, default=DEFAULT_MAX_CO_CHANGES)
    parser.add_argument("--graded", action="store_true", help="label the report for a Graded job")
    args = parser.parse_args(argv)

    if args.log:
        with open(args.log, encoding="utf-8") as handle:
            log_text = handle.read()
    else:
        log_text = sys.stdin.read()

    report = rank_churn_hotspots(
        log_text, max_files=args.max_files, recent_commits=args.recent_commits
    )
    co_changes = find_co_change_pairs(
        log_text,
        min_co_changes=args.min_co_changes,
        min_coupling=args.min_coupling,
        max_pairs=args.max_pairs,
    )
    if args.format == "json":
        sys.stdout.write(render_report_json(report, co_changes, graded=args.graded))
    elif args.format == "markdown":
        sys.stdout.write(render_churn_markdown(report, co_changes, graded=args.graded))
    else:
        sys.stdout.write(render_report_text(report, co_changes, graded=args.graded))
    return 0


#: camelCase spelling of :func:`rank_churn_hotspots` for callers that name the
#: ranker after the task rather than PEP 8.
rank_file_churn_hotspots = rank_churn_hotspots


if __name__ == "__main__":
    sys.exit(run_ranker_cli(sys.argv[1:]))
