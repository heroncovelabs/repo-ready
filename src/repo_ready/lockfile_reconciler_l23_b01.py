"""Parse requirements lock files and report drift between two pinned snapshots.

Pure standard library. ``parse_pins(text)`` reads ``name==version`` lines with
optional ``--hash=sha256:...`` digests (backslash continuations allowed) and
returns ``{normalized_name: Pin}``. Duplicate names and malformed lines raise
``ValueError``.

``reconcile(old, new)`` compares a baseline with a fresh snapshot and classifies
each package name as:

- ``added``: only in ``new``;
- ``removed``: only in ``old``;
- ``upgraded``: version increased;
- ``downgraded``: version decreased;
- ``hash_mismatch``: same version but a different digest set.

``render_markdown`` and ``render_json`` format a ``DriftReport`` deterministically,
with entries sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Mapping

from repo_ready.semver_solver_l23_b01 import normalize_name, parse_version

__all__ = [
    "Pin",
    "DriftEntry",
    "DriftReport",
    "parse_pins",
    "reconcile",
    "render_markdown",
    "render_json",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash_mismatch"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s;]+)\s*(.*)$")
_HASH_RE = re.compile(r"--hash=(sha256:[0-9a-fA-F]{64}|[a-z0-9]+:[^\s]+)")


@dataclass(frozen=True)
class Pin:
    """One pinned package: normalized name, version text and sorted digest tuple."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """One classified difference. ``old``/``new`` are version texts or ``None``."""

    name: str
    kind: str
    old: str | None
    new: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """Drift entries sorted by package name, plus a count per kind."""

    entries: tuple[DriftEntry, ...] = field(default_factory=tuple)

    @property
    def counts(self) -> dict[str, int]:
        return {kind: sum(1 for e in self.entries if e.kind == kind) for kind in KINDS}

    @property
    def clean(self) -> bool:
        return not self.entries


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(stripped)
        lines.append((start, " ".join(buffer)))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer)))
    return lines


def parse_pins(text: object) -> dict[str, Pin]:
    """Parse a requirements lock text into pins keyed by normalized name.

    Raises ``ValueError`` for non-string input, unpinned or malformed lines,
    invalid versions, and a package that is pinned more than once.
    """
    if not isinstance(text, str):
        raise ValueError("lock text must be a string")
    pins: dict[str, Pin] = {}
    for lineno, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # pip options (index URLs etc.) are not pins
        match = _PIN_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: not an exact 'name==version' pin")
        raw_name, version_text, rest = match.groups()
        try:
            parse_version(version_text)
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc}") from None
        name = normalize_name(raw_name)
        if name in pins:
            raise ValueError(f"line {lineno}: duplicate pin for {name}")
        hashes = tuple(sorted({m.group(1).lower() for m in _HASH_RE.finditer(rest)}))
        pins[name] = Pin(name, version_text, hashes)
    return pins


def _classify(name: str, old: Pin | None, new: Pin | None) -> DriftEntry | None:
    if old is None and new is not None:
        return DriftEntry(name, ADDED, None, new.version, (), new.hashes)
    if new is None and old is not None:
        return DriftEntry(name, REMOVED, old.version, None, old.hashes, ())
    assert old is not None and new is not None
    if old.version != new.version:
        newer = parse_version(new.version) > parse_version(old.version)
        kind = UPGRADED if newer else DOWNGRADED
        return DriftEntry(name, kind, old.version, new.version, old.hashes, new.hashes)
    if old.hashes != new.hashes:
        return DriftEntry(name, HASH_MISMATCH, old.version, new.version, old.hashes, new.hashes)
    return None


def reconcile(old: Mapping[str, Pin], new: Mapping[str, Pin]) -> DriftReport:
    """Compare two pin maps and return a ``DriftReport`` sorted by package name."""
    entries = []
    for name in sorted(set(old) | set(new)):
        entry = _classify(name, old.get(name), new.get(name))
        if entry is not None:
            entries.append(entry)
    return DriftReport(tuple(entries))


def _hash_text(hashes: tuple[str, ...]) -> str:
    return ", ".join(hashes) if hashes else "none"


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown table, or a clean-status line when empty."""
    if report.clean:
        return "# Lockfile drift report\n\nNo drift detected.\n"
    lines = [
        "# Lockfile drift report",
        "",
        "| Package | Change | Old | New |",
        "| --- | --- | --- | --- |",
    ]
    for e in report.entries:
        old = e.old if e.old is not None else "-"
        new = e.new if e.new is not None else "-"
        if e.kind == HASH_MISMATCH:
            old = f"{old} ({_hash_text(e.old_hashes)})"
            new = f"{new} ({_hash_text(e.new_hashes)})"
        lines.append(f"| {e.name} | {e.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render the report as deterministic JSON (sorted keys, two-space indent)."""
    payload = {
        "clean": report.clean,
        "counts": report.counts,
        "entries": [
            {
                "name": e.name,
                "kind": e.kind,
                "old": e.old,
                "new": e.new,
                "old_hashes": list(e.old_hashes),
                "new_hashes": list(e.new_hashes),
            }
            for e in report.entries
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"
