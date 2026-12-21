"""Validate multi-task wave manifests before a wave is dispatched.

A wave manifest is a JSON-style mapping describing several tasks launched
together against a public repo or a private repo::

    {
        "wave_id": "wave-7",
        "spend_cap_cents": 5000,
        "tasks": [
            {
                "task_id": "t1",
                "repo_visibility": "public repo",
                "graded": True,
                "target_paths": ["src/pkg/a.py"],
                "verify_commands": ["pytest -q tests/test_a.py"],
                "budget_cents": 1200,
            },
        ],
    }

:func:`parse_wave_manifest` checks the structure and raises
:class:`WaveManifestError` for malformed input.  :func:`validate_wave_manifest`
then reports the policy findings of a well-formed manifest:

* ``duplicate_target_path`` - a normalized path targeted by more than one task;
* ``missing_verification`` - a task with no non-blank verification command;
* ``spend_cap_exceeded`` - the summed task budgets exceed the wave spend cap.

Amounts are integer cents so totals are exact, and every result is sorted so
the output does not depend on input order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
REPO_VISIBILITIES = (PUBLIC_REPO, PRIVATE_REPO)

DUPLICATE_TARGET_PATH = "duplicate_target_path"
MISSING_VERIFICATION = "missing_verification"
SPEND_CAP_EXCEEDED = "spend_cap_exceeded"

SIGNATURE = "The Ormas team"


class WaveManifestError(ValueError):
    """Raised when a wave manifest is structurally invalid."""


@dataclass(frozen=True)
class WaveTask:
    """One task of a wave with normalized, sorted, de-duplicated fields."""

    task_id: str
    repo_visibility: str
    graded: bool
    target_paths: tuple[str, ...]
    verify_commands: tuple[str, ...]
    budget_cents: int


@dataclass(frozen=True)
class WaveManifest:
    """A parsed wave manifest; ``tasks`` are sorted by ``task_id``."""

    wave_id: str
    spend_cap_cents: int
    tasks: tuple[WaveTask, ...]

    @property
    def total_budget_cents(self) -> int:
        return sum(task.budget_cents for task in self.tasks)


@dataclass(frozen=True, order=True)
class WaveIssue:
    """A single policy finding; ``task_ids`` lists the tasks involved."""

    code: str
    subject: str
    task_ids: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class WaveReport:
    """Outcome of :func:`validate_wave_manifest`."""

    wave_id: str
    task_count: int
    total_budget_cents: int
    spend_cap_cents: int
    issues: tuple[WaveIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def normalize_target_path(path: object) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Backslashes become ``/`` and ``.`` or empty components are dropped.
    Raises :class:`WaveManifestError` for non-strings, empty paths, absolute
    paths, ``..`` components and the bare repository root.
    """
    if not isinstance(path, str):
        raise WaveManifestError(
            f"target path must be a string, got {type(path).__name__}"
        )
    text = path.strip().replace("\\", "/")
    if not text:
        raise WaveManifestError("target path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise WaveManifestError(f"target path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise WaveManifestError(f"target path must not escape the repository: {path!r}")
    if not parts:
        raise WaveManifestError(f"target path must name a file or directory: {path!r}")
    return "/".join(parts)


def parse_wave_manifest(manifest: object) -> WaveManifest:
    """Parse and structurally check a JSON-style wave manifest mapping."""
    if not isinstance(manifest, Mapping):
        raise WaveManifestError(
            f"manifest must be a mapping, got {type(manifest).__name__}"
        )
    wave_id = _require_text(manifest, "wave_id", "manifest")
    spend_cap = _require_cents(manifest, "spend_cap_cents", f"wave {wave_id!r}")
    raw_tasks = manifest.get("tasks")
    if not _is_sequence(raw_tasks):
        raise WaveManifestError(f"wave {wave_id!r}: tasks must be a list")
    if not raw_tasks:
        raise WaveManifestError(f"wave {wave_id!r}: tasks must not be empty")

    tasks: dict[str, WaveTask] = {}
    for index, raw_task in enumerate(raw_tasks):
        task = _parse_task(raw_task, f"wave {wave_id!r} task #{index}")
        if task.task_id in tasks:
            raise WaveManifestError(
                f"wave {wave_id!r}: duplicate task_id {task.task_id!r}"
            )
        tasks[task.task_id] = task
    ordered = tuple(tasks[task_id] for task_id in sorted(tasks))
    return WaveManifest(wave_id=wave_id, spend_cap_cents=spend_cap, tasks=ordered)


def validate_wave_manifest(manifest: object) -> WaveReport:
    """Return the sorted policy findings for ``manifest``.

    ``manifest`` may be a raw mapping or an already parsed
    :class:`WaveManifest`.  Structural problems raise
    :class:`WaveManifestError`.
    """
    wave = manifest if isinstance(manifest, WaveManifest) else parse_wave_manifest(manifest)
    issues = [
        *_duplicate_path_issues(wave.tasks),
        *_missing_verification_issues(wave.tasks),
        *_spend_cap_issues(wave),
    ]
    return WaveReport(
        wave_id=wave.wave_id,
        task_count=len(wave.tasks),
        total_budget_cents=wave.total_budget_cents,
        spend_cap_cents=wave.spend_cap_cents,
        issues=tuple(sorted(issues)),
    )


def render_report(report: WaveReport) -> str:
    """Render ``report`` as a Markdown summary suitable for external posting."""
    status = "PASS" if report.ok else "FAIL"
    lines = [
        f"## Graded wave manifest check: {report.wave_id}",
        "",
        f"- Status: **{status}**",
        f"- Tasks: {report.task_count}",
        f"- Total budget: {_format_cents(report.total_budget_cents)}"
        f" of {_format_cents(report.spend_cap_cents)} cap",
        "",
    ]
    if report.issues:
        lines.append("### Issues")
        lines.append("")
        lines.extend(f"- `{issue.code}`: {issue.message}" for issue in report.issues)
    else:
        lines.append("No issues found.")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _parse_task(raw_task: object, where: str) -> WaveTask:
    if not isinstance(raw_task, Mapping):
        raise WaveManifestError(
            f"{where}: task must be a mapping, got {type(raw_task).__name__}"
        )
    task_id = _require_text(raw_task, "task_id", where)
    where = f"task {task_id!r}"

    visibility = raw_task.get("repo_visibility")
    if visibility not in REPO_VISIBILITIES:
        raise WaveManifestError(
            f"{where}: repo_visibility must be one of {list(REPO_VISIBILITIES)},"
            f" got {visibility!r}"
        )
    graded = raw_task.get("graded", False)
    if not isinstance(graded, bool):
        raise WaveManifestError(f"{where}: graded must be a boolean")

    raw_paths = raw_task.get("target_paths")
    if not _is_sequence(raw_paths) or not raw_paths:
        raise WaveManifestError(f"{where}: target_paths must be a non-empty list")
    try:
        paths = {normalize_target_path(path) for path in raw_paths}
    except WaveManifestError as exc:
        raise WaveManifestError(f"{where}: {exc}") from None

    raw_commands = raw_task.get("verify_commands", ())
    if not _is_sequence(raw_commands):
        raise WaveManifestError(f"{where}: verify_commands must be a list")
    for command in raw_commands:
        if not isinstance(command, str):
            raise WaveManifestError(f"{where}: verify_commands must contain strings")
    commands = tuple(command.strip() for command in raw_commands if command.strip())

    return WaveTask(
        task_id=task_id,
        repo_visibility=visibility,
        graded=graded,
        target_paths=tuple(sorted(paths)),
        verify_commands=commands,
        budget_cents=_require_cents(raw_task, "budget_cents", where),
    )


def _duplicate_path_issues(tasks: Sequence[WaveTask]) -> list[WaveIssue]:
    owners: dict[str, list[str]] = {}
    for task in tasks:
        for path in task.target_paths:
            owners.setdefault(path, []).append(task.task_id)
    return [
        WaveIssue(
            code=DUPLICATE_TARGET_PATH,
            subject=path,
            task_ids=tuple(task_ids),
            message=f"{path} is targeted by tasks {', '.join(task_ids)}",
        )
        for path, task_ids in owners.items()
        if len(task_ids) > 1
    ]


def _missing_verification_issues(tasks: Sequence[WaveTask]) -> list[WaveIssue]:
    return [
        WaveIssue(
            code=MISSING_VERIFICATION,
            subject=task.task_id,
            task_ids=(task.task_id,),
            message=f"task {task.task_id} has no verification command",
        )
        for task in tasks
        if not task.verify_commands
    ]


def _spend_cap_issues(wave: WaveManifest) -> list[WaveIssue]:
    total = wave.total_budget_cents
    if total <= wave.spend_cap_cents:
        return []
    return [
        WaveIssue(
            code=SPEND_CAP_EXCEEDED,
            subject=wave.wave_id,
            task_ids=tuple(task.task_id for task in wave.tasks),
            message=(
                f"total budget {_format_cents(total)} exceeds spend cap"
                f" {_format_cents(wave.spend_cap_cents)} by"
                f" {_format_cents(total - wave.spend_cap_cents)}"
            ),
        )
    ]


def _require_text(data: Mapping[str, Any], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WaveManifestError(f"{where}: {key} must be a non-empty string")
    return value.strip()


def _require_cents(data: Mapping[str, Any], key: str, where: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise WaveManifestError(f"{where}: {key} must be an integer number of cents")
    if value < 0:
        raise WaveManifestError(f"{where}: {key} must not be negative")
    return value


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _format_cents(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"
