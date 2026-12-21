"""Format periodic operations check-in snapshots into concise Markdown briefs.

Pure standard library.  A snapshot is a mapping with these keys:

- ``period`` (required): non-empty label for the check-in window, such as
  ``"2026-W51"``.
- ``jobs``: mapping of job counters (``accepted``, ``rejected``, ``pending``
  and ``graded``) to non-negative integers; missing counters default to 0.
- ``repos``: list of mappings with ``name``, ``visibility`` (``"public"`` or
  ``"private"``), ``status`` (``"green"``, ``"amber"`` or ``"red"``) and an
  optional ``note``.
- ``incidents`` and ``next_steps``: lists of short text items.

Unknown keys are rejected with :class:`ValueError`, so fields outside this
schema (for example internal financial details) never reach the brief.
:func:`format_digest` returns deterministic Markdown: repos are ordered by
severity and then by name, free text is collapsed to a single line, and the
brief is signed "The Ormas team".  Repositories are described as a *public
repo* or a *private repo*, and review-backed jobs are *Graded*.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["JOB_COUNTERS", "SIGNATURE", "STATUS_ORDER", "format_digest"]

SIGNATURE = "The Ormas team"
JOB_COUNTERS = ("accepted", "rejected", "pending", "graded")
STATUS_ORDER = ("red", "amber", "green")
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
_SNAPSHOT_KEYS = frozenset({"period", "jobs", "repos", "incidents", "next_steps"})
_REPO_KEYS = frozenset({"name", "visibility", "status", "note"})


def _clean_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = " ".join(value.split())
    if not text:
        raise ValueError(f"{field} must not be empty")
    return text


def _check_keys(data: Mapping[str, Any], allowed: frozenset[str], field: str) -> None:
    unknown = sorted(str(key) for key in data if key not in allowed)
    if unknown:
        raise ValueError(f"{field} has unknown keys: {', '.join(unknown)}")


def _as_list(value: Any, field: str) -> Sequence[Any]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a list")
    return value


def _job_counts(value: Any) -> dict[str, int]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("jobs must be a mapping")
    _check_keys(value, frozenset(JOB_COUNTERS), "jobs")
    counts: dict[str, int] = {}
    for counter in JOB_COUNTERS:
        count = value.get(counter, 0)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"jobs.{counter} must be a non-negative integer")
        counts[counter] = count
    return counts


def _repo_entry(value: Any, index: int) -> dict[str, str]:
    field = f"repos[{index}]"
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    _check_keys(value, _REPO_KEYS, field)
    visibility = value.get("visibility")
    if visibility not in VISIBILITY_LABELS:
        raise ValueError(f"{field}.visibility must be 'public' or 'private'")
    status = value.get("status")
    if status not in STATUS_ORDER:
        raise ValueError(f"{field}.status must be one of {', '.join(STATUS_ORDER)}")
    note = value.get("note")
    return {
        "name": _clean_text(value.get("name"), f"{field}.name"),
        "visibility": visibility,
        "status": status,
        "note": "" if note is None else _clean_text(note, f"{field}.note"),
    }


def _acceptance_rate(counts: Mapping[str, int]) -> str:
    decided = counts["accepted"] + counts["rejected"]
    if decided == 0:
        return "n/a"
    return f"{round(100 * counts['accepted'] / decided)}%"


def _bullets(items: Sequence[Any], field: str, empty: str) -> list[str]:
    lines = [f"- {_clean_text(item, f'{field}[{i}]')}" for i, item in enumerate(items)]
    return lines or [f"- {empty}"]


def format_digest(snapshot: Mapping[str, Any]) -> str:
    """Return a Markdown status brief for one operations check-in snapshot.

    Raises :class:`ValueError` when the snapshot does not match the schema
    described in the module docstring.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("snapshot must be a mapping")
    _check_keys(snapshot, _SNAPSHOT_KEYS, "snapshot")
    period = _clean_text(snapshot.get("period"), "period")
    counts = _job_counts(snapshot.get("jobs"))
    repos = [
        _repo_entry(repo, index)
        for index, repo in enumerate(_as_list(snapshot.get("repos"), "repos"))
    ]
    repos.sort(key=lambda repo: (STATUS_ORDER.index(repo["status"]), repo["name"]))
    overall = repos[0]["status"] if repos else "green"

    lines = [
        f"# Ops check-in: {period}",
        "",
        f"**Overall status:** {overall}",
        "",
        "## Jobs",
        "",
        f"- Accepted: {counts['accepted']}",
        f"- Rejected: {counts['rejected']}",
        f"- Pending: {counts['pending']}",
        f"- Graded: {counts['graded']}",
        f"- Acceptance rate: {_acceptance_rate(counts)}",
        "",
        "## Repos",
        "",
    ]
    for repo in repos:
        line = f"- [{repo['status']}] {repo['name']} ({VISIBILITY_LABELS[repo['visibility']]})"
        lines.append(f"{line}: {repo['note']}" if repo["note"] else line)
    if not repos:
        lines.append("- No repos reported.")
    lines += ["", "## Incidents", ""]
    lines += _bullets(_as_list(snapshot.get("incidents"), "incidents"), "incidents", "None.")
    lines += ["", "## Next steps", ""]
    lines += _bullets(_as_list(snapshot.get("next_steps"), "next_steps"), "next_steps", "None.")
    lines += ["", f"— {SIGNATURE}", ""]
    return "\n".join(lines)
