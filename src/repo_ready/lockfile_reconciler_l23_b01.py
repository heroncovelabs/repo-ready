"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles made of
exact ``name==version`` pins, optionally followed by ``--hash=algo:digest``
options (backslash line continuations, comments, environment markers and
other pip options are tolerated).

:func:`detect_drift` compares a *baseline* lockfile with a *current* one and
classifies every changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` (by PEP 440 ordering) or ``hash_mismatch`` (same version, but
both sides record hashes and the sets differ).  :func:`render_markdown` and
:func:`render_json` turn the result into deterministic reports sorted by
package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import Version, canonicalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockedPin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")
_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>\S+)$"
)


@dataclass(frozen=True)
class LockedPin:
    """An exact pin from a lockfile, with its canonical name."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """One changed pin; versions are ``None`` on the side where it is absent."""

    name: str
    kind: str
    baseline: str | None
    current: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {"name": self.name, "kind": self.kind, "baseline": self.baseline, "current": self.current}


@dataclass(frozen=True)
class DriftReport:
    """All changed pins between two lockfiles, sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        return {kind: sum(entry.kind == kind for entry in self.entries) for kind in DRIFT_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations, returning ``(first line number, line)`` pairs."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = _COMMENT_RE.sub("", raw).rstrip()
        if line.endswith("\\"):
            buffer.append(line[:-1])
            continue
        buffer.append(line)
        lines.append((start, " ".join(buffer).strip()))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer).strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by canonical package name.

    Raises :class:`ValueError` (mentioning the line number) for entries that
    are not exact pins, have an invalid version, or repeat a package.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if not line or line.startswith("-"):
            continue
        hashes = frozenset(_HASH_RE.findall(line))
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise ValueError(f"line {number}: expected an exact 'name==version' pin, got {requirement!r}")
        try:
            Version(match["version"])
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
        name = canonicalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


def _classify(baseline: LockedPin, current: LockedPin) -> str | None:
    old, new = Version(baseline.version), Version(current.version)
    if new > old:
        return "upgraded"
    if new < old:
        return "downgraded"
    if baseline.hashes and current.hashes and baseline.hashes != current.hashes:
        return "hash_mismatch"
    return None


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Classify how the pins in ``current`` differ from those in ``baseline``."""
    old_pins = {canonicalize_name(name): pin for name, pin in baseline.items()}
    new_pins = {canonicalize_name(name): pin for name, pin in current.items()}
    entries: list[DriftEntry] = []
    for name in sorted(old_pins.keys() | new_pins.keys()):
        old, new = old_pins.get(name), new_pins.get(name)
        if old is None:
            kind: str | None = "added"
        elif new is None:
            kind = "removed"
        else:
            kind = _classify(old, new)
        if kind is not None:
            entries.append(
                DriftEntry(name, kind, old.version if old else None, new.version if new else None)
            )
    return DriftReport(tuple(entries))


def _sorted_entries(report: DriftReport) -> list[DriftEntry]:
    return sorted(report.entries, key=lambda entry: (entry.name, entry.kind))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "summary": report.counts(),
        "changes": [entry.to_dict() for entry in _sorted_entries(report)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items())
    lines += [f"**Summary:** {summary}", "", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in _sorted_entries(report):
        lines.append(f"| {entry.name} | {entry.kind} | {entry.baseline or '-'} | {entry.current or '-'} |")
    return "\n".join(lines) + "\n"
