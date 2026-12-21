"""Compare two eval run summaries and highlight task-level outcome changes.

An eval run summary is a JSON object with a ``"tasks"`` field in one of two
shapes, so summaries exported from a public repo or a private repo run can be
compared the same way:

* a list of objects, each with a ``"task_id"`` and either a boolean
  ``"passed"`` or a ``"status"`` string;
* a mapping of task id to a boolean or a ``"status"`` string.

Status strings are matched case-insensitively against ``PASS_STATUSES`` and
``FAIL_STATUSES``; anything else is rejected rather than guessed.  Task ids
are stripped of surrounding whitespace and must be unique within a summary.

``diff_run_summaries`` classifies every task id seen in either run:

* *newly passing*: failed before, passes after;
* *newly regressing*: passed before, fails after;
* *still passing* / *still failing*: unchanged outcome;
* *added* / *removed*: present in only one of the runs.

All task id lists are sorted, so the result and the Markdown report are
deterministic for the same input.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FAIL_STATUSES",
    "PASS_STATUSES",
    "EvalRunDiff",
    "diff_run_summaries",
    "diff_run_summary_files",
    "format_eval_diff_md",
    "parse_run_summary",
]

PASS_STATUSES = frozenset({"pass", "passed", "success", "ok"})
FAIL_STATUSES = frozenset({"fail", "failed", "error", "errored", "timeout"})

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EvalRunDiff:
    """Task outcome changes between a before run and an after run."""

    newly_passing: tuple[str, ...]
    newly_regressing: tuple[str, ...]
    still_passing: tuple[str, ...]
    still_failing: tuple[str, ...]
    added: tuple[tuple[str, bool], ...]
    removed: tuple[tuple[str, bool], ...]
    before_passed: int
    before_total: int
    after_passed: int
    after_total: int

    @property
    def ok(self) -> bool:
        """True when no task that passed before fails after."""
        return not self.newly_regressing


def _parse_outcome(value: object, task_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        status = value.strip().lower()
        if status in PASS_STATUSES:
            return True
        if status in FAIL_STATUSES:
            return False
    raise ValueError(f"invalid outcome for task {task_id!r}: {value!r}")


def _parse_task_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid task id: {value!r}")
    return value.strip()


def _parse_entry(entry: object) -> tuple[str, bool]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"task entry must be an object: {entry!r}")
    task_id = _parse_task_id(entry.get("task_id"))
    if "passed" in entry:
        passed = entry["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"invalid outcome for task {task_id!r}: {passed!r}")
        return task_id, passed
    if "status" in entry:
        return task_id, _parse_outcome(entry["status"], task_id)
    raise ValueError(f'task {task_id!r} needs a "passed" or "status" field')


def parse_run_summary(summary: str | Mapping[str, object]) -> dict[str, bool]:
    """Return ``{task_id: passed}`` for a summary given as JSON text or a mapping."""
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid run summary JSON: {exc}") from None
    if not isinstance(summary, Mapping):
        raise ValueError("run summary must be a JSON object")
    tasks = summary.get("tasks")
    if isinstance(tasks, Mapping):
        pairs = [(_parse_task_id(key), value) for key, value in tasks.items()]
        entries = [(task_id, _parse_outcome(value, task_id)) for task_id, value in pairs]
    elif isinstance(tasks, list):
        entries = [_parse_entry(entry) for entry in tasks]
    else:
        raise ValueError('run summary needs a "tasks" list or mapping')

    outcomes: dict[str, bool] = {}
    for task_id, passed in entries:
        if task_id in outcomes:
            raise ValueError(f"duplicate task id: {task_id!r}")
        outcomes[task_id] = passed
    return outcomes


def diff_run_summaries(
    before: str | Mapping[str, object],
    after: str | Mapping[str, object],
) -> EvalRunDiff:
    """Classify every task id by how its outcome changed between two runs."""
    old = parse_run_summary(before)
    new = parse_run_summary(after)

    def pick(want_old: bool, want_new: bool) -> tuple[str, ...]:
        return tuple(
            task_id
            for task_id in sorted(old.keys() & new.keys())
            if old[task_id] is want_old and new[task_id] is want_new
        )

    return EvalRunDiff(
        newly_passing=pick(False, True),
        newly_regressing=pick(True, False),
        still_passing=pick(True, True),
        still_failing=pick(False, False),
        added=tuple((task_id, new[task_id]) for task_id in sorted(new.keys() - old.keys())),
        removed=tuple((task_id, old[task_id]) for task_id in sorted(old.keys() - new.keys())),
        before_passed=sum(old.values()),
        before_total=len(old),
        after_passed=sum(new.values()),
        after_total=len(new),
    )


def diff_run_summary_files(before_path: str | Path, after_path: str | Path) -> EvalRunDiff:
    """Read two UTF-8 run summary JSON files and diff them."""
    before = Path(before_path).read_text(encoding="utf-8")
    after = Path(after_path).read_text(encoding="utf-8")
    return diff_run_summaries(before, after)


def _rate(passed: int, total: int) -> str:
    if total == 0:
        return "0/0"
    return f"{passed}/{total} ({passed / total:.1%})"


def _section(title: str, items: list[str]) -> list[str]:
    lines = [f"### {title} ({len(items)})", ""]
    lines.extend(f"- {item}" for item in items)
    if not items:
        lines.append("_None._")
    lines.append("")
    return lines


def _ids(task_ids: tuple[str, ...]) -> list[str]:
    return [f"`{task_id}`" for task_id in task_ids]


def _ids_with_outcome(pairs: tuple[tuple[str, bool], ...]) -> list[str]:
    return [f"`{task_id}` ({'pass' if passed else 'fail'})" for task_id, passed in pairs]


def format_eval_diff_md(diff: EvalRunDiff) -> str:
    """Render a Graded eval run diff as Markdown suitable for a PR comment."""
    verdict = "no regressions" if diff.ok else f"{len(diff.newly_regressing)} regression(s)"
    lines = [
        "## Graded eval run diff",
        "",
        f"- Before: {_rate(diff.before_passed, diff.before_total)} passing",
        f"- After: {_rate(diff.after_passed, diff.after_total)} passing",
        f"- Verdict: {verdict}",
        "",
    ]
    lines += _section("Newly regressing", _ids(diff.newly_regressing))
    lines += _section("Newly passing", _ids(diff.newly_passing))
    if diff.added:
        lines += _section("Added", _ids_with_outcome(diff.added))
    if diff.removed:
        lines += _section("Removed", _ids_with_outcome(diff.removed))
    lines.append(f"— {SIGNATURE}")
    return "\n".join(lines) + "\n"
