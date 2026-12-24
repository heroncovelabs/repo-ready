"""Detect drift between two pinned ``requirements`` lockfiles.

:func:`parse_lockfile` reads pip-style lockfiles: one ``name==version`` pin
per logical line, optional extras (``name[extra]``), environment markers
after ``;`` (ignored), any number of ``--hash=algo:digest`` options and
``\\`` line continuations.  Comments, blank lines and other pip options
(``-r``, ``--index-url`` ...) are skipped.  Anything else, including
unpinned requirements, raises :class:`LockfileParseError` with its line
number.

:func:`detect_drift` compares a *baseline* lockfile with a *current* one and
classifies every changed package as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch`` (same version, different hash set).
Versions are compared with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are
the same pin.  :func:`render_markdown` and :func:`render_json` produce
byte-stable reports with entries sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .semver_solver_l23_a01 import InvalidVersion, Version, canonicalize_name, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockPin",
    "LockfileParseError",
    "compare_lockfiles",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash_mismatch"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[0-9A-Fa-f]+)")


class LockfileParseError(ValueError):
    """Raised when a lockfile line is not an exact pin."""


@dataclass(frozen=True)
class LockPin:
    """One pinned requirement: canonical name, version and sorted hashes."""

    name: str
    version: Version
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """A single package whose pin differs between baseline and current."""

    name: str
    kind: str
    baseline: LockPin | None
    current: LockPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "baseline_version": str(self.baseline.version) if self.baseline else None,
            "current_version": str(self.current.version) if self.current else None,
            "baseline_hashes": list(self.baseline.hashes) if self.baseline else [],
            "current_hashes": list(self.current.hashes) if self.current else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        return {kind: sum(entry.kind == kind for entry in self.entries) for kind in KINDS}

    def to_dict(self) -> dict[str, object]:
        return {
            "has_drift": self.has_drift,
            "summary": self.counts(),
            "entries": [entry.to_dict() for entry in self.entries],
        }


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations, strip comments and return ``(line_number, text)`` pairs."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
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


def parse_lockfile(text: str) -> dict[str, LockPin]:
    """Parse a pip-style lockfile into ``{canonical_name: LockPin}``."""
    pins: dict[str, LockPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # pip option such as -r, -c or --index-url
        hashes = tuple(
            sorted({f"{m['algo'].lower()}:{m['digest'].lower()}" for m in _HASH_RE.finditer(line)})
        )
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileParseError(f"line {number}: expected 'name==version', got {line!r}")
        try:
            version = parse_version(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: {exc}") from exc
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = LockPin(name, version, hashes)
    return pins


def _classify(baseline: LockPin | None, current: LockPin | None) -> str | None:
    if baseline is None:
        return ADDED
    if current is None:
        return REMOVED
    if current.version > baseline.version:
        return UPGRADED
    if current.version < baseline.version:
        return DOWNGRADED
    if set(current.hashes) != set(baseline.hashes):
        return HASH_MISMATCH
    return None


def detect_drift(baseline: Mapping[str, LockPin], current: Mapping[str, LockPin]) -> DriftReport:
    """Classify every package whose pin differs between ``baseline`` and ``current``."""
    entries = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            entries.append(DriftEntry(name, kind, old, new))
    return DriftReport(tuple(entries))


def compare_lockfiles(baseline_text: str, current_text: str) -> DriftReport:
    """Parse two lockfile texts and return their drift report."""
    return detect_drift(parse_lockfile(baseline_text), parse_lockfile(current_text))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON with a trailing newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _cell(pin: LockPin | None) -> str:
    return f"`{pin.version}`" if pin else "-"


def _detail(entry: DriftEntry) -> str:
    if entry.kind != HASH_MISMATCH:
        return ""
    assert entry.baseline is not None and entry.current is not None
    missing = sorted(set(entry.baseline.hashes) - set(entry.current.hashes))
    unexpected = sorted(set(entry.current.hashes) - set(entry.baseline.hashes))
    parts = []
    if missing:
        parts.append("missing " + ", ".join(f"`{h}`" for h in missing))
    if unexpected:
        parts.append("new " + ", ".join(f"`{h}`" for h in unexpected))
    return "; ".join(parts)


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    lines.append(", ".join(f"{kind}: {counts[kind]}" for kind in KINDS))
    lines += [
        "",
        "| Package | Change | Baseline | Current | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in report.entries:
        lines.append(
            f"| {entry.name} | {entry.kind} | {_cell(entry.baseline)} | "
            f"{_cell(entry.current)} | {_detail(entry)} |"
        )
    return "\n".join(lines) + "\n"
