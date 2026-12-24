"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles: one
``name==version`` pin per logical line, optional ``--hash=algo:digest``
options, backslash line continuations, ``#`` comments and environment markers
after ``;`` (which are ignored).  Other option lines such as ``--index-url``
or ``-r other.txt`` are skipped.

:func:`detect_drift` compares a baseline lockfile with a current one and
classifies every changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch``.  Versions are compared with PEP 440
semantics, so ``1.0`` and ``1.0.0`` are the same pin.  A hash mismatch is
reported when the version is unchanged, both sides record hashes and the hash
sets differ; hashes are expected to change along with the version.

:func:`render_markdown` and :func:`render_json` produce deterministic reports
sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

from repo_ready.semver_solver_l23_c01 import Version, normalize_name

__all__ = [
    "DriftEntry",
    "DriftKind",
    "DriftReport",
    "LockfileError",
    "Pin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact, parseable pin."""


class DriftKind(str, Enum):
    ADDED = "added"
    REMOVED = "removed"
    UPGRADED = "upgraded"
    DOWNGRADED = "downgraded"
    HASH_MISMATCH = "hash-mismatch"


@dataclass(frozen=True)
class Pin:
    """One locked package: normalised name, exact version and allowed hashes."""

    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: DriftKind
    old: Pin | None
    new: Pin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "old_version": None if self.old is None else str(self.old.version),
            "new_version": None if self.new is None else str(self.new.version),
            "old_hashes": [] if self.old is None else sorted(self.old.hashes),
            "new_hashes": [] if self.new is None else sorted(self.new.hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    """Changed pins sorted by package name."""

    entries: tuple[DriftEntry, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        return {kind.value: sum(entry.kind is kind for entry in self.entries) for kind in DriftKind}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = re.sub(r"(^|\s)#.*", "", raw).rstrip()
        if line.endswith("\\"):
            buffer.append(line[:-1])
            continue
        buffer.append(line)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            lines.append((start, joined))
    return lines


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into ``{normalised name: Pin}`` sorted by name."""
    pins: dict[str, Pin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        match = _PIN_RE.match(line)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        try:
            version = Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(f"line {number}: {exc}") from exc
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        hashes = frozenset(found.lower() for found in _HASH_RE.findall(line[match.end():]))
        pins[name] = Pin(name, version, hashes)
    return dict(sorted(pins.items()))


def _classify(old: Pin | None, new: Pin | None) -> DriftKind | None:
    if old is None:
        return DriftKind.ADDED
    if new is None:
        return DriftKind.REMOVED
    if new.version > old.version:
        return DriftKind.UPGRADED
    if new.version < old.version:
        return DriftKind.DOWNGRADED
    if old.hashes and new.hashes and old.hashes != new.hashes:
        return DriftKind.HASH_MISMATCH
    return None


def detect_drift(baseline: dict[str, Pin], current: dict[str, Pin]) -> DriftReport:
    """Classify how ``current`` pins differ from ``baseline`` pins."""
    entries = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            entries.append(DriftEntry(name, kind, old, new))
    return DriftReport(tuple(entries))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.counts(),
        "entries": [entry.to_dict() for entry in report.entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary followed by a table of changes."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items() if count)
    lines += [f"Summary: {summary}", "", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in report.entries:
        old = "-" if entry.old is None else f"`{entry.old.version}`"
        new = "-" if entry.new is None else f"`{entry.new.version}`"
        lines.append(f"| {entry.name} | {entry.kind.value} | {old} | {new} |")
    return "\n".join(lines) + "\n"
