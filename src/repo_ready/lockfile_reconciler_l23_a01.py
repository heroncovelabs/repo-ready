"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads pip-style lockfiles (``requirements.lock``)
made of ``name==version`` pins, optionally followed by ``--hash=algo:digest``
options and ``\\`` line continuations.  Comments, blank lines and global
options such as ``--index-url`` are ignored.

:func:`detect_drift` compares a *baseline* lock with a *current* lock and
classifies every changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` (by PEP 440 ordering) or ``hash-mismatch`` (same version, but
both sides declare hashes and the hash sets differ).

:func:`render_markdown` and :func:`render_json` produce deterministic reports
sorted by canonical package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_a01 import InvalidVersion, Version, canonicalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockfileParseError",
    "LockedPin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)"
    r"\s*(?:;[^-]*)?(?P<options>.*)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


class LockfileParseError(ValueError):
    """Raised when a lockfile line is not an exact ``name==version`` pin."""


@dataclass(frozen=True)
class LockedPin:
    """One pinned distribution from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """A single pin that differs between the baseline and current locks."""

    name: str
    change: str
    baseline: LockedPin | None
    current: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "change": self.change,
            "baseline_version": self.baseline.version if self.baseline else None,
            "current_version": self.current.version if self.current else None,
            "baseline_hashes": sorted(self.baseline.hashes) if self.baseline else [],
            "current_hashes": sorted(self.current.hashes) if self.current else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def summary(self) -> dict[str, int]:
        return {kind: sum(entry.change == kind for entry in self.entries) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not buffer:
            start = number
        continued = line.endswith("\\")
        buffer.append(line[:-1] if continued else line)
        if not continued:
            joined = " ".join(part.strip() for part in buffer).strip()
            if joined:
                lines.append((start, joined))
            buffer = []
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            lines.append((start, joined))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into ``canonical name -> LockedPin``.

    Raises :class:`LockfileParseError` for unpinned requirements, invalid
    versions or duplicate packages, citing the offending line number.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        match = _PIN_RE.fullmatch(line)
        if match is None:
            raise LockfileParseError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        try:
            Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: {exc}") from exc
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        hashes = frozenset(found["hash"].lower() for found in _HASH_RE.finditer(match["options"]))
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


def _classify(baseline: LockedPin, current: LockedPin) -> str | None:
    old, new = Version.parse(baseline.version), Version.parse(current.version)
    if new > old:
        return "upgraded"
    if new < old:
        return "downgraded"
    if baseline.hashes and current.hashes and baseline.hashes != current.hashes:
        return "hash-mismatch"
    return None


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Compare two parsed lockfiles and return the drift sorted by name."""
    entries: list[DriftEntry] = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        if old is None:
            change: str | None = "added"
        elif new is None:
            change = "removed"
        else:
            change = _classify(old, new)
        if change is not None:
            entries.append(DriftEntry(name, change, old, new))
    return DriftReport(tuple(entries))


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown document with a summary and a table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{count} {kind}" for kind, count in report.summary().items())
    lines += [f"Summary: {summary}", "", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in report.entries:
        baseline = entry.baseline.version if entry.baseline else "-"
        current = entry.current.version if entry.current else "-"
        lines.append(f"| {entry.name} | {entry.change} | {baseline} | {current} |")
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "summary": report.summary(),
        "changes": [entry.to_dict() for entry in report.entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
