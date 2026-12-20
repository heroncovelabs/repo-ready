"""Check that schema migration steps declare a reversible down path.

:func:`checkMigrationDownPaths` takes a sequence of migration steps, each a
mapping with:

- ``id``: a non-blank string naming the step;
- ``version``: a non-negative integer, or a string of digits such as
  ``"0003"``, giving the step's position in the migration order;
- ``down``: the down path, either a non-blank string or a non-empty list of
  non-blank strings; ``None`` or a missing key means no down path;
- ``irreversible`` (optional): ``True`` when the step is deliberately
  one-way, which acknowledges the missing down path.

Each problem is reported with one rule:

- ``invalid_step`` (error): the step is not a mapping or has a malformed
  ``id``, ``version``, ``down`` or ``irreversible`` value; it is not checked
  any further;
- ``duplicate_id`` (error): the id was already used by an earlier step;
- ``duplicate_version`` (error): the version was already used by an earlier
  step;
- ``unordered`` (error): the version is lower than that of an earlier step;
- ``missing_down`` (error): the step declares no down path and is not marked
  irreversible;
- ``irreversible`` (warning): the step is marked irreversible, so rolling
  back past it is impossible.

Only the Python standard library is used and findings are sorted by severity,
step index and rule, so results are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["RULES", "SEVERITIES", "MigrationDownPathFinding", "checkMigrationDownPaths"]

ERROR = "error"
WARNING = "warning"

# Severities from most to least severe; findings are reported in this order.
SEVERITIES = (ERROR, WARNING)

# Rule identifiers in the order findings of equal severity on one step are reported.
RULES = ("invalid_step", "duplicate_id", "duplicate_version", "unordered", "missing_down", "irreversible")

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}


@dataclass(frozen=True)
class MigrationDownPathFinding:
    """One problem with a migration step: ``index`` is its 0-based position.

    ``step_id`` and ``version`` are ``None`` when the step is too malformed
    to provide them.
    """

    index: int
    step_id: str | None
    version: int | None
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_version(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return None


def _has_down(value: object) -> bool | None:
    """Return whether ``value`` declares a down path, or ``None`` when malformed."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        if not all(isinstance(item, str) and item.strip() for item in value):
            return None
        return bool(value)
    return None


def _invalid_reason(step: object) -> str | None:
    if not isinstance(step, Mapping):
        return "is not a mapping"
    step_id = step.get("id")
    if not isinstance(step_id, str) or not step_id.strip():
        return "has no non-blank string id"
    if _parse_version(step.get("version")) is None:
        return "has no non-negative integer version"
    if _has_down(step.get("down")) is None:
        return "has a down path that is not a string or a list of non-blank strings"
    if not isinstance(step.get("irreversible", False), bool):
        return "has a non-boolean irreversible flag"
    return None


def checkMigrationDownPaths(steps: object) -> dict:
    """Check the down paths and ordering of the migration ``steps``.

    Returns a dict with ``findings`` (:class:`MigrationDownPathFinding`
    records sorted by ``SEVERITIES`` order, step index and ``RULES`` order)
    and ``summary`` with ``steps`` (steps checked), ``reversible`` (valid
    steps declaring a down path and not marked irreversible),
    ``irreversible`` (valid steps marked irreversible), ``findings``, a count
    per severity and ``ok`` (true when there is no error).

    Raises:
        TypeError: When ``steps`` is not a list or tuple.
    """
    if not isinstance(steps, (list, tuple)):
        raise TypeError("steps must be a list or tuple")
    findings: list[MigrationDownPathFinding] = []
    seen_ids: dict[str, int] = {}
    seen_versions: dict[int, int] = {}
    highest: tuple[int, int] | None = None
    reversible = irreversible = 0

    for index, step in enumerate(steps):
        reason = _invalid_reason(step)
        if reason is not None:
            raw_id = step.get("id") if isinstance(step, Mapping) else None
            step_id = raw_id if isinstance(raw_id, str) else None
            findings.append(MigrationDownPathFinding(index, step_id, None, "invalid_step", ERROR, f"step {index} {reason}"))
            continue
        step_id = step["id"]
        version = _parse_version(step["version"])
        label = f"step {step_id!r} (version {version})"

        def report(rule: str, severity: str, message: str) -> None:
            findings.append(MigrationDownPathFinding(index, step_id, version, rule, severity, f"{label} {message}"))

        if step_id in seen_ids:
            report("duplicate_id", ERROR, f"reuses the id of step {seen_ids[step_id]}")
        else:
            seen_ids[step_id] = index
        if version in seen_versions:
            report("duplicate_version", ERROR, f"reuses the version of step {seen_versions[version]}")
        else:
            seen_versions[version] = index
        if highest is not None and version < highest[0]:
            report("unordered", ERROR, f"comes after step {highest[1]} with higher version {highest[0]}")
        if highest is None or version > highest[0]:
            highest = (version, index)

        if step.get("irreversible", False):
            irreversible += 1
            report("irreversible", WARNING, "is marked irreversible and cannot be rolled back")
        elif _has_down(step.get("down")):
            reversible += 1
        else:
            report("missing_down", ERROR, "declares no down path")

    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.index, _RULE_ORDER[f.rule]))
    summary: dict[str, object] = {
        "steps": len(steps),
        "reversible": reversible,
        "irreversible": irreversible,
        "findings": len(findings),
    }
    summary.update({severity: sum(f.severity == severity for f in findings) for severity in SEVERITIES})
    summary["ok"] = summary[ERROR] == 0
    return {"findings": findings, "summary": summary}
