"""Parse ``requirements``-style lockfiles and report drift between two of them.

``parse_lockfile(text)`` reads pip lockfile text -- ``name==version`` pins,
optionally followed by ``--hash=algo:digest`` options, with ``\\`` line
continuations and ``#`` comments -- into :class:`LockedPin` records keyed by
canonical package name.

``detect_drift(baseline, current)`` compares two parsed lockfiles (or raw
texts) and classifies each package as one of:

* ``added`` -- present only in ``current``;
* ``removed`` -- present only in ``baseline``;
* ``upgraded`` / ``downgraded`` -- pinned version moved up / down
  (PEP 440 ordering via :mod:`repo_ready.semver_solver_l23_a01`);
* ``hash-mismatch`` -- same version but a different hash set.

Unchanged packages are not reported.  ``render_markdown`` and ``render_json``
produce deterministic reports sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Mapping

from repo_ready.semver_solver_l23_a01 import canonicalize_name, parse_version

__all__ = [
    "LockfileParseError",
    "LockedPin",
    "DriftEntry",
    "DriftReport",
    "KINDS",
    "parse_lockfile",
    "detect_drift",
    "render_markdown",
    "render_json",
]

KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")


class LockfileParseError(ValueError):
    """Raised for a malformed lockfile line."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: str
    hashes: tuple[str, ...] = ()
    line: int = 0


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: str
    old_version: str | None = None
    new_version: str | None = None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "old_hashes": list(self.old_hashes),
            "new_hashes": list(self.new_hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    entries: tuple[DriftEntry, ...] = ()
    unchanged: tuple[str, ...] = field(default=())

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(e for e in self.entries if e.kind == kind)

    def summary(self) -> dict[str, int]:
        counts = {kind: 0 for kind in KINDS}
        for entry in self.entries:
            counts[entry.kind] += 1
        counts["unchanged"] = len(self.unchanged)
        return counts


_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?:\[[^\]]*\])?\s*===?\s*(?P<version>[^\s;\\]+)\s*(?:;[^-]*)?(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*([A-Za-z0-9]+):([0-9A-Fa-f]+)")


def _logical_lines(text: str):
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw
        if not buffer:
            start = number
        # strip comments (a '#' at start or preceded by whitespace)
        line = re.sub(r"(^|\s)#.*$", "", line)
        if line.rstrip().endswith("\\"):
            buffer.append(line.rstrip()[:-1])
            continue
        buffer.append(line)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            yield start, joined
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            yield start, joined


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into ``{canonical_name: LockedPin}``."""
    if not isinstance(text, str):
        raise TypeError("lockfile text must be a string")
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            # global options such as --index-url / -r are ignored
            continue
        match = _PIN_RE.match(line)
        if not match:
            raise LockfileParseError(f"line {number}: not an exact pin: {line!r}")
        name = canonicalize_name(match.group("name"))
        version = match.group("version")
        try:
            version = str(parse_version(version))
        except ValueError as exc:
            raise LockfileParseError(f"line {number}: {exc}") from None
        rest = match.group("rest")
        hashes = tuple(sorted({f"{algo.lower()}:{digest.lower()}" for algo, digest in _HASH_RE.findall(rest)}))
        leftover = _HASH_RE.sub("", rest).strip()
        if leftover:
            raise LockfileParseError(f"line {number}: unexpected text {leftover!r}")
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = LockedPin(name, version, hashes, number)
    return pins


def _coerce(lock: str | Mapping[str, LockedPin]) -> Mapping[str, LockedPin]:
    return parse_lockfile(lock) if isinstance(lock, str) else lock


def detect_drift(
    baseline: str | Mapping[str, LockedPin],
    current: str | Mapping[str, LockedPin],
) -> DriftReport:
    """Classify drift from ``baseline`` to ``current``."""
    old = _coerce(baseline)
    new = _coerce(current)
    entries: list[DriftEntry] = []
    unchanged: list[str] = []
    for name in sorted(set(old) | set(new)):
        before, after = old.get(name), new.get(name)
        if before is None:
            entries.append(DriftEntry(name, "added", None, after.version, (), after.hashes))
            continue
        if after is None:
            entries.append(DriftEntry(name, "removed", before.version, None, before.hashes, ()))
            continue
        v_old, v_new = parse_version(before.version), parse_version(after.version)
        if v_new > v_old:
            kind = "upgraded"
        elif v_new < v_old:
            kind = "downgraded"
        elif set(before.hashes) != set(after.hashes):
            kind = "hash-mismatch"
        else:
            unchanged.append(name)
            continue
        entries.append(DriftEntry(name, kind, before.version, after.version, before.hashes, after.hashes))
    return DriftReport(tuple(entries), tuple(unchanged))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, sorted, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "entries": [e.to_dict() for e in sorted(report.entries, key=lambda e: (e.name, e.kind))],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = report.summary()
    lines.append(
        "Summary: " + ", ".join(f"{kind} {summary[kind]}" for kind in KINDS) + f", unchanged {summary['unchanged']}"
    )
    lines.append("")
    lines.append("| Package | Change | Old | New |")
    lines.append("| --- | --- | --- | --- |")
    for entry in sorted(report.entries, key=lambda e: (e.name, e.kind)):
        old = entry.old_version or "-"
        new = entry.new_version or "-"
        if entry.kind == "hash-mismatch":
            old = f"{old} ({len(entry.old_hashes)} hashes)"
            new = f"{new} ({len(entry.new_hashes)} hashes)"
        lines.append(f"| {entry.name} | {entry.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"
