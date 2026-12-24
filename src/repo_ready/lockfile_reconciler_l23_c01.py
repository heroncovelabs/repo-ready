"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles in which
every requirement is pinned with ``==`` and may carry ``--hash`` options,
including backslash line continuations.  Comments, blank lines and pip
option lines (``-r``, ``--index-url`` ...) are skipped; extras and
environment markers are accepted and ignored.

:func:`detect_drift` compares a *baseline* lockfile with a *current* one and
classifies each differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` (by PEP 440 ordering) or ``hash-mismatch`` (same version, but
both sides list hashes and the sets differ).  :func:`render_markdown` and
:func:`render_json` produce reports sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, normalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftReport",
    "LockedPin",
    "LockfileParseError",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?"
    r"\s*==\s*(?P<version>\S+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


class LockfileParseError(ValueError):
    """Raised when a lockfile line is not a valid ``==`` pin."""


@dataclass(frozen=True)
class LockedPin:
    """One pinned package; ``name`` is PEP 503 normalised."""

    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinChange:
    """A single drifted pin between baseline and current lockfiles."""

    name: str
    kind: str
    old: LockedPin | None
    new: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": str(self.old.version) if self.old else None,
            "new_version": str(self.new.version) if self.new else None,
            "old_hashes": sorted(self.old.hashes) if self.old else [],
            "new_hashes": sorted(self.new.hashes) if self.new else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All drifted pins, sorted by package name."""

    changes: tuple[PinChange, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        return {kind: sum(c.kind == kind for c in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer, start = "", 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not buffer:
            start = number
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        if buffer.strip():
            lines.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        lines.append((start, buffer.strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by normalised name, in sorted order."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement, _, options = line.partition(" --")
        match = _PIN_RE.fullmatch(requirement.split(";", 1)[0].strip())
        if match is None:
            raise LockfileParseError(f"line {number}: expected 'name==version', got {line!r}")
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        try:
            version = Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: {exc}") from exc
        hashes = frozenset(m["hash"].lower() for m in _HASH_RE.finditer("--" + options))
        pins[name] = LockedPin(name, version, hashes)
    return dict(sorted(pins.items()))


def _classify(old: LockedPin | None, new: LockedPin | None) -> str | None:
    if old is None:
        return "added"
    if new is None:
        return "removed"
    if new.version > old.version:
        return "upgraded"
    if new.version < old.version:
        return "downgraded"
    if old.hashes and new.hashes and old.hashes != new.hashes:
        return "hash-mismatch"
    return None


def detect_drift(
    baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]
) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``current``."""
    changes = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            changes.append(PinChange(name, kind, old, new))
    return DriftReport(tuple(changes))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.counts(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        return "\n".join([*lines, "No drift detected.", ""])
    summary = ", ".join(f"{kind}: {count}" for kind, count in report.counts().items())
    lines += [f"Summary: {summary}", "", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"]
    for change in report.changes:
        old = f"`{change.old.version}`" if change.old else "-"
        new = f"`{change.new.version}`" if change.new else "-"
        lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    return "\n".join([*lines, ""])
