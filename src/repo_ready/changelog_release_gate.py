"""Gate a release on changelog coverage of its change inventory.

Pure standard library.  :func:`evaluateChangelogReleaseGate` takes two
injected sequences:

- ``changes``: the release's change inventory.  Each change is a mapping with
  a non-empty string ``id`` (for example ``"PR-42"``) and an optional boolean
  ``skip_changelog`` that exempts it from coverage (``False`` by default).
- ``entries``: the parsed changelog entries.  Each entry is a mapping with a
  ``section`` (one of :data:`SECTIONS`), a non-empty string ``summary`` and a
  non-empty list ``changes`` of the change ids it covers.

Every problem becomes a :class:`GateFinding`.  Findings are sorted by rule in
:data:`RULES` order, then by their position in the input, so identical inputs
always yield identical results.  The release may ship when the result is
empty.  ``changes`` or ``entries`` that are not lists or tuples raise
:class:`TypeError`; everything else is reported as a finding.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DUPLICATE_CHANGE",
    "MALFORMED_CHANGE",
    "MALFORMED_ENTRY",
    "MISSING_ENTRY",
    "RULES",
    "SECTIONS",
    "UNKNOWN_CHANGE",
    "GateFinding",
    "evaluateChangelogReleaseGate",
]

#: Rules, in report order.
MALFORMED_CHANGE = "malformed_change"
DUPLICATE_CHANGE = "duplicate_change"
MALFORMED_ENTRY = "malformed_entry"
UNKNOWN_CHANGE = "unknown_change"
MISSING_ENTRY = "missing_entry"
RULES: tuple[str, ...] = (
    MALFORMED_CHANGE,
    DUPLICATE_CHANGE,
    MALFORMED_ENTRY,
    UNKNOWN_CHANGE,
    MISSING_ENTRY,
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Keep a Changelog section names accepted for an entry.
SECTIONS: tuple[str, ...] = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")


@dataclass(frozen=True)
class GateFinding:
    """One gate failure: ``rule`` broken by ``subject`` at input ``field``."""

    rule: str
    subject: str
    field: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


def _require_sequence(value: object, name: str) -> None:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")


def _collect_changes(
    changes: list | tuple, findings: list[GateFinding]
) -> tuple[set[str], list[str]]:
    """Return every known change id and, in inventory order, those needing coverage."""
    seen: set[str] = set()
    required: list[str] = []
    for index, change in enumerate(changes):
        field = f"changes[{index}]"
        if not isinstance(change, Mapping):
            findings.append(GateFinding(MALFORMED_CHANGE, field, field, f"{field} must be a mapping"))
            continue
        change_id = change.get("id")
        if _is_blank(change_id):
            findings.append(
                GateFinding(MALFORMED_CHANGE, field, f"{field}.id", f"{field}.id must be a non-empty string")
            )
            continue
        change_id = change_id.strip()
        skip = change.get("skip_changelog", False)
        if not isinstance(skip, bool):
            findings.append(
                GateFinding(
                    MALFORMED_CHANGE,
                    change_id,
                    f"{field}.skip_changelog",
                    f"{field}.skip_changelog must be a boolean",
                )
            )
        if change_id in seen:
            findings.append(
                GateFinding(DUPLICATE_CHANGE, change_id, f"{field}.id", f"change {change_id!r} is listed twice")
            )
            continue
        seen.add(change_id)
        if skip is not True:
            required.append(change_id)
    return seen, required


def _collect_entries(
    entries: list | tuple, known: set[str], findings: list[GateFinding]
) -> set[str]:
    """Return the change ids covered by well-formed entries."""
    covered: set[str] = set()
    for index, entry in enumerate(entries):
        field = f"entries[{index}]"
        if not isinstance(entry, Mapping):
            findings.append(GateFinding(MALFORMED_ENTRY, field, field, f"{field} must be a mapping"))
            continue
        problems: list[GateFinding] = []
        section = entry.get("section")
        if section not in SECTIONS:
            problems.append(
                GateFinding(
                    MALFORMED_ENTRY,
                    field,
                    f"{field}.section",
                    f"{field}.section must be one of {', '.join(SECTIONS)}",
                )
            )
        if _is_blank(entry.get("summary")):
            problems.append(
                GateFinding(
                    MALFORMED_ENTRY, field, f"{field}.summary", f"{field}.summary must be a non-empty string"
                )
            )
        refs = entry.get("changes")
        if not isinstance(refs, list) or not refs or any(_is_blank(ref) for ref in refs):
            problems.append(
                GateFinding(
                    MALFORMED_ENTRY,
                    field,
                    f"{field}.changes",
                    f"{field}.changes must be a non-empty list of change ids",
                )
            )
        findings.extend(problems)
        if problems:
            # A malformed entry cannot vouch for any change.
            continue
        for ref_index, ref in enumerate(refs):
            ref = ref.strip()
            if ref in known:
                covered.add(ref)
            else:
                findings.append(
                    GateFinding(
                        UNKNOWN_CHANGE,
                        field,
                        f"{field}.changes[{ref_index}]",
                        f"{field} references unknown change {ref!r}",
                    )
                )
    return covered


def evaluateChangelogReleaseGate(changes: object, entries: object) -> list[GateFinding]:
    """Return the sorted findings that block releasing ``changes``.

    An empty list means every non-exempt change is covered by at least one
    well-formed changelog entry and no entry references an unknown change.

    Raises:
        TypeError: When ``changes`` or ``entries`` is not a list or tuple.
    """
    _require_sequence(changes, "changes")
    _require_sequence(entries, "entries")
    findings: list[GateFinding] = []
    known, required = _collect_changes(changes, findings)
    covered = _collect_entries(entries, known, findings)
    for change_id in required:
        if change_id not in covered:
            findings.append(
                GateFinding(
                    MISSING_ENTRY, change_id, "entries", f"change {change_id!r} has no changelog entry"
                )
            )
    # The sort is stable, so findings of one rule keep their input order.
    return sorted(findings, key=lambda finding: _RULE_ORDER[finding.rule])
