"""Parse pinned requirements lockfiles and classify drift between two of them.

A lockfile is a pip ``requirements.txt`` in which every requirement is an
exact ``name==version`` pin, optionally followed by ``--hash=algo:digest``
options (possibly over ``\\``-continued lines)::

    requests==2.31.0 \\
        --hash=sha256:aaaa \\
        --hash=sha256:bbbb

Comments, blank lines and pip options (``-r``, ``--index-url`` ...) are
skipped; environment markers after ``;`` are ignored.

:func:`detect_drift` compares a *baseline* lock with a *current* one and
classifies each package as added, removed, upgraded, downgraded or
hash-mismatched (same version, different hash set).  Versions are compared
with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are the same pin.  Reports
render deterministically to Markdown or JSON, sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import InvalidVersion, Version, normalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockfileParseError",
    "LockedPin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*"
    r"==\s*(?P<version>[^\s;]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9_]+:[A-Fa-f0-9]+)")


class LockfileParseError(ValueError):
    """Raised for lines that are not exact pins, or duplicate pins."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class LockedPin:
    """One ``name==version`` pin with its sorted ``algo:digest`` hashes."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not buffer:
            start = number
        continued = line.endswith("\\")
        buffer.append(line.removesuffix("\\").strip())
        if not continued:
            joined = " ".join(part for part in buffer if part)
            if joined:
                lines.append((start, joined))
            buffer = []
    if buffer and any(buffer):
        lines.append((start, " ".join(part for part in buffer if part)))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by normalised package name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement = line.partition(" --")[0]
        match = _PIN_RE.fullmatch(requirement.split(";", 1)[0].strip())
        if match is None:
            raise LockfileParseError(number, f"expected an exact 'name==version' pin: {line!r}")
        try:
            Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(number, str(exc)) from exc
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(number, f"duplicate pin for {name!r}")
        hashes = tuple(sorted({h.lower() for h in _HASH_RE.findall(line)}))
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


@dataclass(frozen=True)
class DriftEntry:
    """A single drifted package; ``None`` marks the side where it is absent."""

    name: str
    kind: str
    baseline: LockedPin | None
    current: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "change": self.kind,
            "baseline_version": self.baseline.version if self.baseline else None,
            "current_version": self.current.version if self.current else None,
            "baseline_hashes": list(self.baseline.hashes) if self.baseline else [],
            "current_hashes": list(self.current.hashes) if self.current else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All drifted packages, sorted by name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def of_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)

    def summary(self) -> dict[str, int]:
        return {kind: len(self.of_kind(kind)) for kind in CHANGE_KINDS}


def _classify(baseline: LockedPin | None, current: LockedPin | None) -> str | None:
    if baseline is None:
        return "added"
    if current is None:
        return "removed"
    old, new = Version.parse(baseline.version), Version.parse(current.version)
    if new > old:
        return "upgraded"
    if new < old:
        return "downgraded"
    if baseline.hashes != current.hashes:
        return "hash-mismatch"
    return None


def detect_drift(baseline: dict[str, LockedPin], current: dict[str, LockedPin]) -> DriftReport:
    """Classify every package whose pin differs between ``baseline`` and ``current``."""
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
        "summary": report.summary(),
        "entries": [entry.to_dict() for entry in report.entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table followed by a summary line."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += ["| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in report.entries:
        old = entry.baseline.version if entry.baseline else "-"
        new = entry.current.version if entry.current else "-"
        lines.append(f"| {entry.name} | {entry.kind} | {old} | {new} |")
    counts = ", ".join(f"{count} {kind}" for kind, count in report.summary().items())
    lines += ["", f"Summary: {counts}."]
    return "\n".join(lines) + "\n"
