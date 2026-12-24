"""Parse pip-style requirements lock files and report drift between two snapshots.

Pure standard library. ``parse_lockfile`` reads lines of the form
``name==version [--hash=algo:digest ...]`` (backslash continuations and
``#`` comments are allowed; pip option lines such as ``--index-url`` are
ignored). Each package may appear once. Versions are compared with PEP 440
ordering from ``semver_solver_l23_a01``.

``reconcile_lockfiles(baseline, current)`` classifies every package name
present in either snapshot as:

- ``added``: only in ``current``;
- ``removed``: only in ``baseline``;
- ``upgraded``: the version increased;
- ``downgraded``: the version decreased;
- ``hash_mismatched``: same version, but the set of ``--hash=`` digests differs.

Entries are sorted by canonical package name. ``render_markdown`` and
``render_json`` produce deterministic reports from a ``DriftReport``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_a01 import (
    InvalidVersionError,
    canonicalize_name,
    parse_version,
)

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockPin",
    "LockfileError",
    "reconcile_lockfiles",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCHED = "hash_mismatched"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCHED)


class LockfileError(ValueError):
    """Raised when a lock file contains a malformed or duplicate pin."""


@dataclass(frozen=True)
class LockPin:
    """One pinned package: canonical name, version text and sorted hash digests."""

    name: str
    version: str
    hashes: tuple[str, ...]


@dataclass(frozen=True)
class DriftEntry:
    """One classified difference for a package.

    ``old_version``/``new_version`` are ``None`` when the package is absent on
    that side. ``old_hashes``/``new_hashes`` hold the digests of each side.
    """

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...]
    new_hashes: tuple[str, ...]


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name, plus per-kind counts."""

    entries: tuple[DriftEntry, ...] = field(default_factory=tuple)

    @property
    def counts(self) -> dict[str, int]:
        """Count of entries per kind, including kinds with zero entries."""
        result = {kind: 0 for kind in KINDS}
        for entry in self.entries:
            result[entry.kind] += 1
        return result

    @property
    def clean(self) -> bool:
        """True when the two snapshots carry no drift at all."""
        return not self.entries


def _parse_line(text: str, lineno: int) -> LockPin | None:
    line = text.split("#", 1)[0].strip() if " #" in text or text.lstrip().startswith("#") else text.strip()
    if not line or line.startswith("-"):
        return None
    tokens = line.split()
    requirement = tokens[0]
    if "==" not in requirement:
        raise LockfileError(f"line {lineno}: requirement {requirement!r} is not pinned with ==")
    raw_name, raw_version = requirement.split("==", 1)
    if not raw_name or not raw_version:
        raise LockfileError(f"line {lineno}: malformed pin {requirement!r}")
    try:
        parse_version(raw_version)
    except InvalidVersionError as exc:
        raise LockfileError(f"line {lineno}: {exc}") from exc
    hashes: set[str] = set()
    for token in tokens[1:]:
        if token.startswith("--hash="):
            digest = token[len("--hash=") :]
            if not digest:
                raise LockfileError(f"line {lineno}: empty --hash= digest")
            hashes.add(digest)
    return LockPin(canonicalize_name(raw_name), raw_version, tuple(sorted(hashes)))


def parse_lockfile(text: str) -> dict[str, LockPin]:
    """Return a mapping of canonical name to ``LockPin`` for a requirements lock text.

    Backslash-continued lines are joined before parsing. Raises ``LockfileError``
    for non-string input, requirements not pinned with ``==``, invalid versions,
    empty hash digests or a package pinned twice.
    """
    if not isinstance(text, str):
        raise LockfileError(f"lock text must be a string, got {type(text).__name__}")
    logical: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        logical.append((start, buffer + stripped))
        buffer = ""
    if buffer:
        logical.append((start, buffer))

    pins: dict[str, LockPin] = {}
    for lineno, line in logical:
        pin = _parse_line(line, lineno)
        if pin is None:
            continue
        if pin.name in pins:
            raise LockfileError(f"line {lineno}: duplicate pin for {pin.name}")
        pins[pin.name] = pin
    return pins


def _kind(old: LockPin | None, new: LockPin | None) -> str | None:
    if old is None:
        return ADDED
    if new is None:
        return REMOVED
    old_version = parse_version(old.version)
    new_version = parse_version(new.version)
    if new_version > old_version:
        return UPGRADED
    if new_version < old_version:
        return DOWNGRADED
    if old.hashes != new.hashes:
        return HASH_MISMATCHED
    return None


def reconcile_lockfiles(baseline: str, current: str) -> DriftReport:
    """Compare two requirements lock texts and classify every drifting package."""
    old_pins = parse_lockfile(baseline)
    new_pins = parse_lockfile(current)
    entries: list[DriftEntry] = []
    for name in sorted(set(old_pins) | set(new_pins)):
        old = old_pins.get(name)
        new = new_pins.get(name)
        kind = _kind(old, new)
        if kind is None:
            continue
        entries.append(
            DriftEntry(
                name=name,
                kind=kind,
                old_version=old.version if old else None,
                new_version=new.version if new else None,
                old_hashes=old.hashes if old else (),
                new_hashes=new.hashes if new else (),
            )
        )
    return DriftReport(tuple(entries))


def _cell(value: str | None) -> str:
    return "-" if value is None else value


def render_markdown(report: DriftReport) -> str:
    """Render a deterministic Markdown table, sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    counts = report.counts
    lines.append("| Kind | Count |")
    lines.append("| --- | --- |")
    for kind in KINDS:
        lines.append(f"| {kind} | {counts[kind]} |")
    lines.append("")
    if report.clean:
        lines.append("No drift detected.")
        lines.append("")
        return "\n".join(lines)
    lines.append("| Package | Kind | Old version | New version |")
    lines.append("| --- | --- | --- | --- |")
    for entry in report.entries:
        lines.append(
            f"| {entry.name} | {entry.kind} | {_cell(entry.old_version)} | {_cell(entry.new_version)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_json(report: DriftReport) -> str:
    """Render a deterministic JSON document with sorted keys and entries sorted by name."""
    payload = {
        "clean": report.clean,
        "counts": report.counts,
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
