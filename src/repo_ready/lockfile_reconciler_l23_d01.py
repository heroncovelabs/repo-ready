"""Detect drift between two pinned ``requirements`` lockfiles.

:func:`parse_lockfile` reads pip-style lockfiles: one ``name==version`` pin
per logical line, optional ``--hash=algo:digest`` options, ``\\`` line
continuations, ``#`` comments, extras and environment markers.  Global
option lines such as ``--index-url`` are skipped.

:func:`detect_drift` compares a baseline lockfile with a current one and
classifies every changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` (ordered by PEP 440) or ``hash-mismatch`` (same version, but
the recorded hashes differ).  Reports render deterministically as Markdown
or JSON, sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_d01 import Version, normalize_name

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*"
    r"===?\s*(?P<version>[^\s;#]+)\s*(?:;[^#]*)?$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>\S+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact pin."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: str
    baseline_version: str | None
    current_version: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "kind": self.kind,
            "baseline_version": self.baseline_version,
            "current_version": self.current_version,
        }


@dataclass(frozen=True)
class DriftReport:
    entries: tuple[DriftEntry, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        return {kind: sum(entry.kind == kind for entry in self.entries) for kind in DRIFT_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer, start = "", 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0] if not raw.lstrip().startswith("#") else ""
        if not buffer:
            start = number
        if line.rstrip().endswith("\\"):
            buffer += line.rstrip()[:-1] + " "
            continue
        buffer += line
        if buffer.strip():
            lines.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        lines.append((start, buffer.strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile text into pins keyed by normalised package name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        hashes = frozenset(match["hash"] for match in _HASH_RE.finditer(line))
        requirement = _HASH_RE.sub("", line).strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin: {requirement!r}")
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name}")
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


def _compare(baseline: str, current: str) -> int:
    old, new = Version.parse(baseline), Version.parse(current)
    return (new > old) - (new < old)


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Classify how ``current`` pins differ from ``baseline`` pins."""
    entries: list[DriftEntry] = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        if old is None:
            entries.append(DriftEntry(name, "added", None, new.version))
        elif new is None:
            entries.append(DriftEntry(name, "removed", old.version, None))
        elif (order := _compare(old.version, new.version)) != 0:
            kind = "upgraded" if order > 0 else "downgraded"
            entries.append(DriftEntry(name, kind, old.version, new.version))
        elif old.hashes and new.hashes and old.hashes != new.hashes:
            entries.append(DriftEntry(name, "hash-mismatch", old.version, new.version))
    return DriftReport(tuple(entries))


def render_markdown(report: DriftReport) -> str:
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items() if count)
    lines += [f"Summary: {summary}", "", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in report.entries:
        lines.append(
            f"| {entry.name} | {entry.kind} | {entry.baseline_version or '-'} | {entry.current_version or '-'} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    payload = {
        "has_drift": report.has_drift,
        "counts": report.counts(),
        "entries": [entry.to_dict() for entry in report.entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
