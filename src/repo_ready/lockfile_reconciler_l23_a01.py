"""Parse pinned requirements lockfiles and classify drift between two snapshots.

* :func:`parse_lockfile` reads ``name==version`` pins with optional
  ``--hash=algo:digest`` options and ``\\`` line continuations.
* :func:`reconcile` compares a baseline pin set with a current one and
  classifies every package as added, removed, upgraded, downgraded or
  hash-mismatched (same version, different hash set).  Unchanged packages are
  not reported.
* :func:`render_markdown` and :func:`render_json` emit the report with packages
  sorted by normalised name, so identical inputs always give identical output.

Uses the Python standard library only.  Versions are compared with the PEP 440
ordering from :mod:`repo_ready.semver_solver_l23_a01`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_a01 import InvalidVersion, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockfileError",
    "Pin",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[^\s;\\]+)\s*(?P<rest>.*)"
)
_HASH_RE = re.compile(r"--hash[= ]\s*([A-Za-z0-9_-]+):([0-9A-Fa-f]+)")
_KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")


class LockfileError(ValueError):
    """Raised when a lockfile line cannot be understood."""


@dataclass(frozen=True)
class Pin:
    """One pinned requirement.  ``name`` is normalised (PEP 503); ``hashes`` is sorted."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """A single drift item.  ``kind`` is one of the classification names."""

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...] = field(default=())

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def of_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into pins keyed by normalised name.

    Blank lines and ``#`` comment lines are skipped, as are option lines that
    start with ``-`` (for example ``--index-url``).  Hashes on a continuation
    line belong to the pin that precedes them.  Raises :class:`LockfileError`
    for a pin with an invalid version, a malformed hash, a hash that appears
    before any pin, or a duplicate package name.
    """
    if not isinstance(text, str):
        raise LockfileError("lockfile must be a string")
    logical: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        line = raw.strip()
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        logical.append(buffer)
        buffer = ""
    if buffer.strip():
        logical.append(buffer)

    pins: dict[str, Pin] = {}
    current: str | None = None
    for line in logical:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--hash"):
            if current is None:
                raise LockfileError(f"hash option before any pin: {line!r}")
            pins[current] = _with_hashes(pins[current], line)
            continue
        if line.startswith("-"):
            current = None
            continue
        match = _PIN_RE.fullmatch(line.split(" #", 1)[0].strip())
        if match is None:
            raise LockfileError(f"not a pinned requirement: {line!r}")
        version = match.group("version")
        try:
            parse_version(version)
        except InvalidVersion as exc:
            raise LockfileError(f"invalid version for {match.group('name')}: {exc}") from exc
        name = normalize_name(match.group("name"))
        if name in pins:
            raise LockfileError(f"duplicate pin for {name}")
        pins[name] = Pin(name, version, ())
        current = name
        if "--hash" in match.group("rest"):
            pins[name] = _with_hashes(pins[name], match.group("rest"))
    return pins


def _with_hashes(pin: Pin, text: str) -> Pin:
    found = _HASH_RE.findall(text)
    if not found:
        raise LockfileError(f"malformed hash option: {text!r}")
    hashes = {*pin.hashes, *(f"{algo}:{digest.lower()}" for algo, digest in found)}
    return Pin(pin.name, pin.version, tuple(sorted(hashes)))


def _order(old: str, new: str) -> int:
    a, b = parse_version(old), parse_version(new)
    return (a > b) - (a < b)


def reconcile(baseline: Mapping[str, Pin], current: Mapping[str, Pin]) -> DriftReport:
    """Classify drift from ``baseline`` to ``current``.

    * added: only in ``current``; removed: only in ``baseline``.
    * upgraded / downgraded: version changed, higher / lower in PEP 440 order.
    * hash_mismatch: same version but a different set of hashes.
    """
    entries: list[DriftEntry] = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        if old is None and new is not None:
            entries.append(DriftEntry(name, "added", None, new.version, (), new.hashes))
        elif new is None and old is not None:
            entries.append(DriftEntry(name, "removed", old.version, None, old.hashes, ()))
        elif old is not None and new is not None:
            if old.version != new.version:
                order = _order(old.version, new.version)
                kind = "upgraded" if order < 0 else "downgraded" if order > 0 else None
                if kind is None:
                    kind = "hash_mismatch" if old.hashes != new.hashes else None
                if kind is not None:
                    entries.append(
                        DriftEntry(name, kind, old.version, new.version, old.hashes, new.hashes)
                    )
            elif old.hashes != new.hashes:
                entries.append(
                    DriftEntry(
                        name, "hash_mismatch", old.version, new.version, old.hashes, new.hashes
                    )
                )
    return DriftReport(tuple(entries))


def _cell(value: str | None) -> str:
    return "-" if value is None else value


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table sorted by package name."""
    if not report.has_drift:
        return "# Lockfile drift report\n\nNo drift detected.\n"
    lines = [
        "# Lockfile drift report",
        "",
        "| Package | Change | Old version | New version |",
        "| --- | --- | --- | --- |",
    ]
    for entry in sorted(report.entries, key=lambda e: e.name):
        lines.append(
            f"| {entry.name} | {entry.kind} | {_cell(entry.old_version)} | "
            f"{_cell(entry.new_version)} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as deterministic JSON (sorted keys, sorted by package name)."""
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
            for entry in sorted(report.entries, key=lambda e: e.name)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
