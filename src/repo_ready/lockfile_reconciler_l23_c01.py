"""Requirements lockfile parser and drift reconciler.

Parses pip-style requirements lockfiles (``name==version`` pins, optional
``--hash=algo:digest`` options, backslash continuations, comments and
environment markers) and compares a baseline lock against a current one.
Each package is classified as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch`` (same version, different hash set).
Reports render deterministically as Markdown or JSON, sorted by package name.
Version ordering uses :mod:`repo_ready.semver_solver_l23_c01`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, canonicalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockfileParseError",
    "Pin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")


class LockfileParseError(ValueError):
    """Raised for malformed lockfile lines; message carries the line number."""


@dataclass(frozen=True)
class Pin:
    name: str
    version: str
    hashes: frozenset[str] = frozenset()
    line: int = 0


_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>[^\s;\\]+)\s*(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[A-Fa-f0-9]+)")


def _logical_lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw
        if not buf:
            start = number
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buf.append(stripped[:-1])
            continue
        buf.append(line)
        out.append((start, " ".join(buf)))
        buf = []
    if buf:
        out.append((start, " ".join(buf)))
    return out


def _strip_comment(line: str) -> str:
    # A comment starts at '#' at line start or preceded by whitespace.
    match = re.search(r"(^|\s)#", line)
    return line[: match.start()] if match else line


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into ``{canonical_name: Pin}``.

    Option-only lines (``-r``, ``--index-url`` ...) are ignored. Unpinned or
    malformed requirement lines raise :class:`LockfileParseError`, as do
    duplicate pins for the same package.
    """
    pins: dict[str, Pin] = {}
    for number, logical in _logical_lines(text):
        line = _strip_comment(logical).strip()
        if not line or line.startswith("-"):
            continue
        match = _PIN_RE.match(line)
        if not match:
            raise LockfileParseError(f"line {number}: expected 'name==version' pin")
        version = match.group("version")
        try:
            Version(version)
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: invalid version") from exc
        rest = match.group("rest")
        hashes = frozenset(
            f"{m.group('algo').lower()}:{m.group('digest').lower()}" for m in _HASH_RE.finditer(rest)
        )
        name = canonicalize_name(match.group("name"))
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name}")
        pins[name] = Pin(name, version, hashes, number)
    return pins


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: str
    old_version: str | None = None
    new_version: str | None = None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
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
    entries: tuple[DriftEntry, ...] = field(default_factory=tuple)

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        counts = {kind: 0 for kind in DRIFT_KINDS}
        for entry in self.entries:
            counts[entry.kind] += 1
        return counts

    def by_kind(self, kind: str) -> list[DriftEntry]:
        return [e for e in self.entries if e.kind == kind]


def _coerce(lock: str | dict[str, Pin]) -> dict[str, Pin]:
    return parse_lockfile(lock) if isinstance(lock, str) else lock


def detect_drift(baseline: str | dict[str, Pin], current: str | dict[str, Pin]) -> DriftReport:
    """Compare two lockfiles (text or parsed) and classify every difference."""
    old, new = _coerce(baseline), _coerce(current)
    entries: list[DriftEntry] = []
    for name in sorted(set(old) | set(new)):
        before, after = old.get(name), new.get(name)
        if before is None and after is not None:
            entries.append(DriftEntry(name, "added", None, after.version, (), tuple(sorted(after.hashes))))
            continue
        if after is None and before is not None:
            entries.append(DriftEntry(name, "removed", before.version, None, tuple(sorted(before.hashes)), ()))
            continue
        assert before is not None and after is not None
        old_v, new_v = Version(before.version), Version(after.version)
        old_h, new_h = tuple(sorted(before.hashes)), tuple(sorted(after.hashes))
        if new_v > old_v:
            kind = "upgraded"
        elif new_v < old_v:
            kind = "downgraded"
        elif before.hashes != after.hashes:
            kind = "hash_mismatch"
        else:
            continue
        entries.append(DriftEntry(name, kind, before.version, after.version, old_h, new_h))
    return DriftReport(tuple(entries))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, sorted, indented JSON with a trailing newline."""
    payload = {
        "summary": report.counts(),
        "has_drift": report.has_drift,
        "entries": [e.to_dict() for e in sorted(report.entries, key=lambda e: (e.name, e.kind))],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    return "-" if value is None else value.replace("|", "\\|")


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table sorted by package."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    lines.append("| Kind | Count |")
    lines.append("| --- | ---: |")
    for kind in DRIFT_KINDS:
        lines.append(f"| {kind} | {counts[kind]} |")
    lines += ["", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"]
    for entry in sorted(report.entries, key=lambda e: (e.name, e.kind)):
        lines.append(f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.old_version)} | {_cell(entry.new_version)} |")
    return "\n".join(lines) + "\n"
