"""Deterministic plain-text release rollback checklist.

``render_rollback_checklist`` takes a release record, a mapping such as::

    {
        "version": "1.4.0",
        "artifact_digest": "sha256:<64 lowercase hex digits>",
        "schema_migrations": [{"name": "0042_add_index", "reversible": True, "rollback_tested": True}],
        "feature_flags": [{"name": "new_checkout", "disable_verified": True}],
        "data_backfills": [{"name": "fill_totals", "state": "completed", "reversible": True}],
    }

and marks every item ``READY``, ``BLOCKED`` or ``N/A`` (not applicable).  The
go/no-go rules are listed in :data:`GO_NO_GO_RULES` and printed with each
checklist.  The record is treated as untrusted and checked conservatively:
evidence counts only when it is literally ``True``, and anything missing or
malformed blocks the rollback.

Only the Python standard library is used.  Items are sorted by name, so the
order of a record's lists does not change the output.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.release_readiness_check import is_semver

__all__ = [
    "RollbackChecklist",
    "render_rollback_checklist",
]

READY = "READY"
BLOCKED = "BLOCKED"
NOT_APPLICABLE = "N/A"

GO_NO_GO_RULES: tuple[str, ...] = (
    "GO only when no item is BLOCKED; a single BLOCKED item means NO-GO.",
    "The version must be valid SemVer and the artifact digest a sha256 or sha512 digest.",
    "An applied schema migration must be reversible and have a tested rollback.",
    "An enabled feature flag must have a verified way to disable it.",
    "A completed data backfill must be reversible or have a verified backup; a running one blocks.",
    "A section may be N/A only when declared as an empty list; an omitted section blocks.",
)

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}|sha512:[0-9a-f]{128}")
_BACKFILL_STATES = ("not_started", "running", "completed")


@dataclass(frozen=True)
class ChecklistItem:
    """One line of the checklist."""

    section: str
    name: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"section": self.section, "name": self.name, "status": self.status, "reason": self.reason}


@dataclass(frozen=True)
class RollbackChecklist:
    """Evaluated rollback checklist; build one with :meth:`from_release`.

    ``version`` is ``None`` when the record has no valid version.
    """

    version: str | None
    items: tuple[ChecklistItem, ...]

    @classmethod
    def from_release(cls, release: Mapping[str, Any]) -> RollbackChecklist:
        """Evaluate ``release``; raise ``TypeError`` if it is not a mapping."""
        if not isinstance(release, Mapping):
            raise TypeError("release must be a mapping")
        version = release.get("version")
        valid_version = is_semver(version) and "\n" not in version
        digest = release.get("artifact_digest")
        valid_digest = isinstance(digest, str) and _DIGEST.fullmatch(digest) is not None

        items = [
            ChecklistItem("Release", "version", READY, f"{version} is valid SemVer")
            if valid_version
            else ChecklistItem("Release", "version", BLOCKED, "missing or not valid SemVer"),
            ChecklistItem("Release", "artifact digest", READY, digest)
            if valid_digest
            else ChecklistItem("Release", "artifact digest", BLOCKED, "missing or not a sha256/sha512 digest"),
        ]
        for key, section, evaluate in _SECTIONS:
            items.extend(_evaluate_section(release, key, section, evaluate))
        return cls(version=version if valid_version else None, items=tuple(items))

    @property
    def blockers(self) -> tuple[ChecklistItem, ...]:
        return tuple(item for item in self.items if item.status == BLOCKED)

    @property
    def go(self) -> bool:
        """True when there are items and none of them is blocked."""
        return bool(self.items) and not self.blockers

    @property
    def decision(self) -> str:
        return "GO" if self.go else "NO-GO"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "decision": self.decision,
            "items": [item.to_dict() for item in self.items],
        }

    def render(self) -> str:
        """Return the checklist as plain text ending in a newline."""
        lines = [f"Release rollback checklist: {self.version or '(unknown version)'}"]
        section = None
        for item in self.items:
            if item.section != section:
                section = item.section
                lines += ["", f"{section}:"]
            lines.append(f"  [{item.status}] {item.name} - {item.reason}")
        lines += ["", "Go/no-go rules:"]
        lines += [f"  {number}. {rule}" for number, rule in enumerate(GO_NO_GO_RULES, 1)]
        counts = ", ".join(
            f"{sum(item.status == status for item in self.items)} {label}"
            for status, label in ((READY, "ready"), (BLOCKED, "blocked"), (NOT_APPLICABLE, "not applicable"))
        )
        lines += ["", f"Summary: {counts}", f"Decision: {self.decision}"]
        return "\n".join(lines) + "\n"


def render_rollback_checklist(release: Mapping[str, Any]) -> str:
    """Render the plain-text rollback checklist for ``release``."""
    return RollbackChecklist.from_release(release).render()


def _migration(entry: Mapping[str, Any]) -> tuple[str, str]:
    applied = entry.get("applied", True)
    if applied is False:
        return NOT_APPLICABLE, "not applied"
    if applied is not True:
        return BLOCKED, "applied must be true or false"
    if entry.get("reversible") is not True:
        return BLOCKED, "not confirmed reversible"
    if entry.get("rollback_tested") is not True:
        return BLOCKED, "rollback not tested"
    return READY, "reversible and rollback tested"


def _flag(entry: Mapping[str, Any]) -> tuple[str, str]:
    enabled = entry.get("enabled", True)
    if enabled is False:
        return NOT_APPLICABLE, "not enabled"
    if enabled is not True:
        return BLOCKED, "enabled must be true or false"
    if entry.get("disable_verified") is not True:
        return BLOCKED, "disabling not verified"
    return READY, "disabling verified"


def _backfill(entry: Mapping[str, Any]) -> tuple[str, str]:
    state = entry.get("state")
    if state not in _BACKFILL_STATES:
        return BLOCKED, f"state must be one of: {', '.join(_BACKFILL_STATES)}"
    if state == "not_started":
        return NOT_APPLICABLE, "not started"
    if state == "running":
        return BLOCKED, "still running"
    if entry.get("reversible") is True:
        return READY, "completed and reversible"
    if entry.get("backup_verified") is True:
        return READY, "completed and backup verified"
    return BLOCKED, "completed without reversal or verified backup"


_Evaluator = Callable[[Mapping[str, Any]], tuple[str, str]]

_SECTIONS: tuple[tuple[str, str, _Evaluator], ...] = (
    ("schema_migrations", "Schema migrations", _migration),
    ("feature_flags", "Feature flags", _flag),
    ("data_backfills", "Data backfills", _backfill),
)


def _evaluate_section(
    release: Mapping[str, Any], key: str, section: str, evaluate: _Evaluator
) -> list[ChecklistItem]:
    entries = release.get(key)
    if not isinstance(entries, (list, tuple)):
        reason = "section omitted" if entries is None else "section is not a list"
        return [ChecklistItem(section, "(section)", BLOCKED, reason)]
    if not entries:
        return [ChecklistItem(section, "(none)", NOT_APPLICABLE, "declared empty")]

    names = [_name(entry) for entry in entries]
    items = []
    for name, entry in zip(names, entries):
        if name is None:
            # No positional label: output must not depend on list order.
            items.append(ChecklistItem(section, "(unnamed)", BLOCKED, "entry has no printable name"))
        elif names.count(name) > 1:
            items.append(ChecklistItem(section, name, BLOCKED, "duplicate name"))
        else:
            items.append(ChecklistItem(section, name, *evaluate(entry)))
    return sorted(items, key=lambda item: (item.name, item.status, item.reason))


def _name(entry: object) -> str | None:
    """Return the entry's name, or ``None`` if unusable.

    Non-printable characters are refused so a name cannot forge checklist lines.
    """
    if not isinstance(entry, Mapping):
        return None
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        return None
    return name.strip()
