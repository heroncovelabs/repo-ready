"""Parse hash-pinned requirements lockfiles and report drift between two pin sets.

Pure standard library.

* :func:`parse_lockfile` reads ``name==version [--hash=sha256:...]...`` lines.
  Blank lines and ``#`` comments are ignored, trailing ``\\`` continuations are
  joined, and duplicate or malformed entries raise ``ValueError``.
* :func:`reconcile` compares a baseline lock with a current lock and classifies
  every package as ``added``, ``removed``, ``upgraded``, ``downgraded``,
  ``hash_mismatched`` or ``unchanged``.
* :func:`render_markdown` and :func:`render_json` produce a deterministic report
  with every section sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_c01 import normalize_name, parse_version

__all__ = [
    "DriftEntry",
    "LockPin",
    "ReconcileReport",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[^\s;\\]+)(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash[= ](?P<hash>[A-Za-z0-9_-]+:[0-9a-fA-F]+)")
_HASH_SHAPE_RE = re.compile(r"^[A-Za-z0-9_-]+:[0-9a-fA-F]+$")

CATEGORIES = ("added", "removed", "upgraded", "downgraded", "hash_mismatched")


@dataclass(frozen=True)
class LockPin:
    """An exact pin: normalised ``name``, ``version`` text and sorted ``hashes``."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """One package whose pin changed. ``old``/``new`` are ``None`` when absent."""

    name: str
    category: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReconcileReport:
    """Drift entries sorted by name. ``unchanged`` counts identical pins."""

    entries: tuple[DriftEntry, ...] = field(default=())
    unchanged: int = 0

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_category(self, category: str) -> tuple[DriftEntry, ...]:
        if category not in CATEGORIES:
            raise ValueError(f"unknown category: {category!r}")
        return tuple(entry for entry in self.entries if entry.category == category)


def parse_lockfile(text: object) -> dict[str, LockPin]:
    """Parse lockfile text into ``{normalised_name: LockPin}``."""
    if not isinstance(text, str):
        raise ValueError(f"lockfile text must be a string, got {type(text).__name__}")
    pins: dict[str, LockPin] = {}
    for number, logical in _logical_lines(text):
        match = _LINE_RE.match(logical)
        if match is None:
            raise ValueError(f"line {number}: malformed pin {logical!r}")
        name = normalize_name(match.group("name"))
        version = match.group("version")
        try:
            parse_version(version)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
        hashes: list[str] = []
        rest = match.group("rest").strip()
        for hash_match in _HASH_RE.finditer(rest):
            hashes.append(hash_match.group("hash").lower())
        leftover = _HASH_RE.sub("", rest).strip()
        if leftover:
            raise ValueError(f"line {number}: unexpected text {leftover!r}")
        if name in pins:
            raise ValueError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = LockPin(name, version, tuple(sorted(set(hashes))))
    return pins


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not buffer:
            if not stripped or stripped.startswith("#"):
                continue
            start = number
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        lines.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        lines.append((start, buffer.strip()))
    return lines


def reconcile(
    baseline: Mapping[str, LockPin],
    current: Mapping[str, LockPin],
) -> ReconcileReport:
    """Classify pin changes from ``baseline`` to ``current``."""
    for label, pins in (("baseline", baseline), ("current", current)):
        if not isinstance(pins, Mapping):
            raise ValueError(f"{label} must be a mapping of pins")
        for key, pin in pins.items():
            if not isinstance(pin, LockPin):
                raise ValueError(f"{label} entry {key!r} must be a LockPin")
    entries: list[DriftEntry] = []
    unchanged = 0
    for name in sorted(set(baseline) | set(current)):
        old = baseline.get(name)
        new = current.get(name)
        if old is None and new is not None:
            entries.append(DriftEntry(name, "added", None, new.version, (), new.hashes))
        elif new is None and old is not None:
            entries.append(DriftEntry(name, "removed", old.version, None, old.hashes, ()))
        elif old is not None and new is not None:
            entry = _compare_pins(name, old, new)
            if entry is None:
                unchanged += 1
            else:
                entries.append(entry)
    return ReconcileReport(tuple(entries), unchanged)


def _compare_pins(name: str, old: LockPin, new: LockPin) -> DriftEntry | None:
    old_key = parse_version(old.version)
    new_key = parse_version(new.version)
    if new_key > old_key:
        category = "upgraded"
    elif new_key < old_key:
        category = "downgraded"
    elif old.hashes != new.hashes:
        category = "hash_mismatched"
    else:
        return None
    return DriftEntry(name, category, old.version, new.version, old.hashes, new.hashes)


def render_markdown(report: ReconcileReport) -> str:
    """Render the report as Markdown with one table per category."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append(f"No drift detected ({report.unchanged} pins unchanged).")
        return "\n".join(lines) + "\n"
    lines.append(f"Unchanged pins: {report.unchanged}")
    for category in CATEGORIES:
        rows = report.by_category(category)
        if not rows:
            continue
        lines.extend(["", f"## {category.replace('_', ' ').title()} ({len(rows)})", ""])
        lines.append("| Package | Old | New |")
        lines.append("| --- | --- | --- |")
        for entry in rows:
            lines.append(
                f"| {entry.name} | {entry.old_version or '-'} | {entry.new_version or '-'} |"
            )
    return "\n".join(lines) + "\n"


def render_json(report: ReconcileReport) -> str:
    """Render the report as JSON with sorted keys and entries sorted by name."""
    payload = {
        "has_drift": report.has_drift,
        "unchanged": report.unchanged,
        "entries": [
            {
                "name": entry.name,
                "category": entry.category,
                "old_version": entry.old_version,
                "new_version": entry.new_version,
                "old_hashes": list(entry.old_hashes),
                "new_hashes": list(entry.new_hashes),
            }
            for entry in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
