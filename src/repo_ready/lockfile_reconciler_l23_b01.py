"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt``-style file in which every requirement
is pinned with ``==`` (or ``===``) and may carry ``--hash=algo:digest``
options, optionally spread over ``\\``-continued lines::

    requests==2.31.0 \\
        --hash=sha256:aaaa...
    idna==3.6 ; python_version >= "3.8"

Comments, blank lines and other pip options (``-r``, ``--index-url`` ...)
are ignored.  :func:`detect_drift` compares a baseline lockfile with a
current one and classifies every difference as ``added``, ``removed``,
``upgraded``, ``downgraded`` or ``hash-mismatch`` (same version, different
hash set).  :func:`render_markdown` and :func:`render_json` produce
deterministic reports sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import InvalidVersion, normalize_name, parse_version

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
CHANGE_KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?:===|==)\s*(?P<version>[^\s;]+)\s*(?:;.*)?$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not a valid pin."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinChange:
    name: str
    kind: str
    baseline: LockedPin | None
    current: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "change": self.kind,
            "baseline_version": self.baseline.version if self.baseline else None,
            "current_version": self.current.version if self.current else None,
            "baseline_hashes": list(self.baseline.hashes) if self.baseline else [],
            "current_hashes": list(self.current.hashes) if self.current else [],
        }


@dataclass(frozen=True)
class DriftReport:
    changes: tuple[PinChange, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def summary(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\``-continued lines and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer, start = "", 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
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
    """Parse lockfile ``text`` into pins keyed by normalised name, sorted by name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        hashes = tuple(sorted({match["hash"].lower() for match in _HASH_RE.finditer(line)}))
        requirement = _HASH_RE.sub("", line).strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact '==' pin, got {requirement!r}")
        try:
            parse_version(match["version"])
        except InvalidVersion as exc:
            raise LockfileError(f"line {number}: {exc}") from exc
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name}")
        pins[name] = LockedPin(name, match["version"], hashes)
    return dict(sorted(pins.items()))


def _classify(baseline: LockedPin | None, current: LockedPin | None) -> str | None:
    if baseline is None:
        return ADDED
    if current is None:
        return REMOVED
    old, new = parse_version(baseline.version), parse_version(current.version)
    if new > old:
        return UPGRADED
    if new < old:
        return DOWNGRADED
    if set(baseline.hashes) != set(current.hashes):
        return HASH_MISMATCH
    return None


def detect_drift(baseline: dict[str, LockedPin], current: dict[str, LockedPin]) -> DriftReport:
    """Compare two parsed lockfiles; changes are sorted by package name."""
    changes = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            changes.append(PinChange(name, kind, old, new))
    return DriftReport(tuple(changes))


def reconcile(baseline_text: str, current_text: str) -> DriftReport:
    """Parse two lockfile texts and return their drift report."""
    return detect_drift(parse_lockfile(baseline_text), parse_lockfile(current_text))


def render_markdown(report: DriftReport) -> str:
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = report.summary()
    lines.append("Summary: " + ", ".join(f"{summary[kind]} {kind}" for kind in CHANGE_KINDS))
    lines.extend(["", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"])
    for change in report.changes:
        old = change.baseline.version if change.baseline else "-"
        new = change.current.version if change.current else "-"
        lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
