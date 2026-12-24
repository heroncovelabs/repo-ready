"""Parse requirements lock files and classify drift between two lock snapshots.

Pure standard library. Main entry points:

- ``parse_lock(text)``: parse ``name==version`` pins (with optional
  ``--hash=`` digests, comments and backslash continuations) into a
  ``{normalized_name: LockPin}`` mapping. Malformed lines raise ``LockParseError``.
- ``reconcile(old, new)``: compare two parsed lock mappings and classify each
  package as ``added``, ``removed``, ``upgraded``, ``downgraded`` or
  ``hash_mismatch``. Entries are sorted by package name.
- ``render_markdown(report)`` and ``render_json(report)``: deterministic report
  rendering sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_b01 import InvalidVersionError, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockParseError",
    "LockPin",
    "parse_lock",
    "reconcile",
    "render_json",
    "render_markdown",
]

_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z0-9])(?:\[[^\]]*\])?\s*===?\s*([^\s;]+)\s*(;.*)?$")
_HASH_RE = re.compile(r"--hash=(sha256:[0-9a-fA-F]{64}|[a-z0-9]+:[0-9a-fA-F]+)")

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash_mismatch"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)


class LockParseError(ValueError):
    """Raised when a lock file line is malformed; the message names the line number."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class LockPin:
    """One pinned requirement: normalized name, version text and sorted hash digests."""

    name: str
    version: str
    hashes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DriftEntry:
    """A single drift finding. ``old`` and ``new`` are the pinned versions (or ``None``)."""

    name: str
    kind: str
    old: str | None
    new: str | None
    old_hashes: tuple[str, ...] = field(default_factory=tuple)
    new_hashes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DriftReport:
    """Drift entries sorted by package name."""

    entries: tuple[DriftEntry, ...]

    @property
    def clean(self) -> bool:
        """True when there is no drift at all."""
        return not self.entries

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        """Return the entries of one drift kind, in name order."""
        return tuple(e for e in self.entries if e.kind == kind)


def parse_lock(text: object) -> dict[str, LockPin]:
    """Parse requirements lock text into pins keyed by normalized name.

    Blank lines and comments are ignored; ``\\`` continuations are joined.
    Every pin must use ``==`` (or ``===``) with an exact, valid version.
    Duplicate names with different versions raise ``LockParseError``.
    """
    if not isinstance(text, str):
        raise LockParseError(f"lock text must be a string, got {type(text).__name__}")
    pins: dict[str, LockPin] = {}
    for lineno, logical in _logical_lines(text):
        if logical.startswith("-"):
            continue  # pip options such as --index-url carry no pin
        requirement, _, _ = logical.partition(" --hash")
        hashes = tuple(sorted(set(_HASH_RE.findall(logical))))
        match = _PIN_RE.match(requirement.strip())
        if match is None:
            raise LockParseError(f"line {lineno}: not an exact pin: {requirement.strip()!r}")
        raw_name, version_text = match.group(1), match.group(2)
        try:
            parse_version(version_text)
        except InvalidVersionError as exc:
            raise LockParseError(f"line {lineno}: invalid version {version_text!r}") from exc
        name = normalize_name(raw_name)
        pin = LockPin(name, version_text, hashes)
        previous = pins.get(name)
        if previous is not None and previous.version != version_text:
            raise LockParseError(f"line {lineno}: {name} pinned twice ({previous.version} and {version_text})")
        if previous is not None:
            pin = LockPin(name, version_text, tuple(sorted(set(previous.hashes) | set(hashes))))
        pins[name] = pin
    return pins


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return ``(start_line, text)`` for non-empty lines."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        stripped = re.sub(r"(?:^|\s)#.*$", "", raw)
        if stripped.rstrip().endswith("\\"):
            buffer.append(stripped.rstrip()[:-1])
            continue
        buffer.append(stripped)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            lines.append((start, joined))
    return lines


def reconcile(old: dict[str, LockPin], new: dict[str, LockPin]) -> DriftReport:
    """Classify drift from ``old`` to ``new`` pins.

    - ``added``: present only in ``new``; ``removed``: present only in ``old``.
    - ``upgraded`` / ``downgraded``: version changed to a higher / lower version.
    - ``hash_mismatch``: same version but a different set of digests.
    Unchanged packages produce no entry. Entries are sorted by name.
    """
    entries: list[DriftEntry] = []
    for name in sorted(set(old) | set(new)):
        before = old.get(name)
        after = new.get(name)
        if before is None:
            entries.append(DriftEntry(name, ADDED, None, after.version, (), after.hashes))
            continue
        if after is None:
            entries.append(DriftEntry(name, REMOVED, before.version, None, before.hashes, ()))
            continue
        if before.version != after.version:
            newer = parse_version(after.version) > parse_version(before.version)
            kind = UPGRADED if newer else DOWNGRADED
            entries.append(DriftEntry(name, kind, before.version, after.version, before.hashes, after.hashes))
        elif set(before.hashes) != set(after.hashes):
            entries.append(
                DriftEntry(name, HASH_MISMATCH, before.version, after.version, before.hashes, after.hashes)
            )
    return DriftReport(tuple(entries))


def _json_entry(entry: DriftEntry) -> dict:
    """Return a JSON-serialisable dict with stable keys for one drift entry."""
    return {
        "name": entry.name,
        "kind": entry.kind,
        "old": entry.old,
        "new": entry.new,
        "old_hashes": list(entry.old_hashes),
        "new_hashes": list(entry.new_hashes),
    }


def render_json(report: DriftReport) -> str:
    """Render the report as deterministic JSON sorted by package name."""
    payload = {
        "clean": report.clean,
        "counts": {kind: len(report.by_kind(kind)) for kind in KINDS},
        "entries": [_json_entry(e) for e in report.entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


_MD_TITLES = {
    ADDED: "Added",
    REMOVED: "Removed",
    UPGRADED: "Upgraded",
    DOWNGRADED: "Downgraded",
    HASH_MISMATCH: "Hash mismatch",
}


def render_markdown(report: DriftReport) -> str:
    """Render the report as Markdown: a summary line, then one table per non-empty kind."""
    lines = ["# Lockfile drift report", ""]
    if report.clean:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = ", ".join(f"{kind}: {len(report.by_kind(kind))}" for kind in KINDS)
    lines.append(f"Summary: {counts}")
    for kind in KINDS:
        group = report.by_kind(kind)
        if not group:
            continue
        lines.extend(["", f"## {_MD_TITLES[kind]}", "", "| Package | Old | New |", "| --- | --- | --- |"])
        for entry in group:
            old = entry.old if entry.old is not None else "-"
            new = entry.new if entry.new is not None else "-"
            lines.append(f"| {entry.name} | {old} | {new} |")
    return "\n".join(lines) + "\n"
