"""Parse requirements lockfiles and reconcile drift between two snapshots.

``parse_lockfile`` reads pip-style pins (``name==version`` with optional
``--hash=sha256:...`` options).  ``reconcile`` compares a baseline lock with a
current lock and classifies every package as added, removed, upgraded,
downgraded, hash-mismatched or unchanged.  ``render_markdown`` and
``render_json`` produce deterministic reports sorted by normalised name.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import normalize_name, parse_version

__all__ = [
    "LockPin",
    "DriftEntry",
    "DriftReport",
    "LockfileError",
    "parse_lockfile",
    "reconcile",
    "render_markdown",
    "render_json",
]


class LockfileError(ValueError):
    """Raised for malformed lockfile lines."""


@dataclass(frozen=True)
class LockPin:
    """A single pinned requirement from a lockfile."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """One package's drift classification between baseline and current."""

    name: str
    kind: str  # added, removed, upgraded, downgraded, hash-mismatch
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """Drift entries sorted by normalised package name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def of_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)


def parse_lockfile(text: str) -> dict[str, LockPin]:
    """Parse lockfile text into pins keyed by normalised name.

    Blank lines and lines starting with ``#`` are ignored.  A trailing
    backslash continues a line.  Raises ``LockfileError`` for lines that are
    not ``name==version`` pins, for unparseable versions, and for duplicate
    names.
    """
    if not isinstance(text, str):
        raise LockfileError("lockfile text must be a string")
    pins: dict[str, LockPin] = {}
    for lineno, line in enumerate(_logical_lines(text), start=1):
        pin = _parse_pin_line(line, lineno)
        if pin is None:
            continue
        if pin.name in pins:
            raise LockfileError(f"line {lineno}: duplicate pin for {pin.name}")
        pins[pin.name] = pin
    return pins


def _logical_lines(text: str) -> Iterable[str]:
    buffer = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        yield buffer
        buffer = ""
    if buffer.strip():
        yield buffer


def _parse_pin_line(line: str, lineno: int) -> LockPin | None:
    content = line.split(" #", 1)[0].strip()
    if not content or content.startswith("#"):
        return None
    tokens = content.split()
    requirement, options = tokens[0], tokens[1:]
    if "==" not in requirement:
        raise LockfileError(f"line {lineno}: expected name==version, got {requirement!r}")
    raw_name, version = requirement.split("==", 1)
    if not raw_name or not version:
        raise LockfileError(f"line {lineno}: malformed pin {requirement!r}")
    try:
        parse_version(version)
        name = normalize_name(raw_name)
    except ValueError as exc:
        raise LockfileError(f"line {lineno}: {exc}") from exc
    hashes: list[str] = []
    for option in options:
        if option.startswith("--hash="):
            digest = option[len("--hash=") :]
            if not digest.startswith("sha256:") or len(digest) <= len("sha256:"):
                raise LockfileError(f"line {lineno}: unsupported hash {digest!r}")
            hashes.append(digest)
        else:
            raise LockfileError(f"line {lineno}: unsupported option {option!r}")
    return LockPin(name, version, tuple(hashes))


def _sort_key(version: str) -> object:
    return parse_version(version)


def reconcile(
    baseline: Mapping[str, LockPin],
    current: Mapping[str, LockPin],
) -> DriftReport:
    """Classify differences between ``baseline`` and ``current`` pins.

    A package whose version is unchanged but whose hash set differs is
    reported as ``hash-mismatch``.  Versions are compared with PEP 440
    ordering.  Entries are sorted by normalised name.
    """
    entries: list[DriftEntry] = []
    for name in sorted(set(baseline) | set(current)):
        old = baseline.get(name)
        new = current.get(name)
        if old is None and new is not None:
            entries.append(DriftEntry(name, "added", None, new.version, (), new.hashes))
        elif new is None and old is not None:
            entries.append(DriftEntry(name, "removed", old.version, None, old.hashes, ()))
        elif old is not None and new is not None:
            if old.version != new.version:
                kind = "upgraded" if _sort_key(new.version) > _sort_key(old.version) else "downgraded"
                entries.append(
                    DriftEntry(name, kind, old.version, new.version, old.hashes, new.hashes)
                )
            elif set(old.hashes) != set(new.hashes):
                entries.append(
                    DriftEntry(name, "hash-mismatch", old.version, new.version, old.hashes, new.hashes)
                )
    return DriftReport(tuple(entries))


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown document with a table per kind."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append("| Package | Change | Old | New |")
    lines.append("| --- | --- | --- | --- |")
    for entry in report.entries:
        lines.append(
            f"| {entry.name} | {entry.kind} | {entry.old_version or '-'} | {entry.new_version or '-'} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render the report as deterministic, sorted JSON."""
    payload = {
        "has_drift": report.has_drift,
        "entries": [
            {
                "name": entry.name,
                "kind": entry.kind,
                "old_version": entry.old_version,
                "new_version": entry.new_version,
                "old_hashes": list(entry.old_hashes),
                "new_hashes": list(entry.new_hashes),
            }
            for entry in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
