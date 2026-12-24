"""Detect and report drift between two pinned requirements lockfiles.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles in which
every requirement is an exact ``==`` (or ``===``) pin, optionally followed by
``--hash=algo:digest`` options and backslash line continuations.  Comments,
blank lines, environment markers, extras and global options (``-r``,
``--index-url`` ...) are ignored.

:func:`detect_drift` compares a baseline lock against a candidate lock and
classifies each differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch`` (same version, different hash set).
Versions are compared with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are
the same pin.

:func:`render_markdown` and :func:`render_json` produce deterministic reports
with changes sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_b01 import Version, normalize_name

__all__ = [
    "DriftReport",
    "LockedPin",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

ChangeKind = Literal["added", "removed", "upgraded", "downgraded", "hash_mismatch"]
CHANGE_KINDS: tuple[ChangeKind, ...] = (
    "added",
    "removed",
    "upgraded",
    "downgraded",
    "hash_mismatch",
)

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*={2,3}\s*(?P<version>[^\s;]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>\S+)")


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile; ``hashes`` are sorted and de-duplicated."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinChange:
    """A single drifted package between the baseline and candidate locks."""

    name: str
    kind: ChangeKind
    old_version: str | None
    new_version: str | None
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
    """All drifted pins, sorted by package name."""

    changes: tuple[PinChange, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def summary(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations, strip comments; yield (first line number, line)."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not buffer:
            start = number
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


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse a pinned requirements lockfile into pins keyed by normalised name.

    Raises :class:`ValueError` (naming the line) for requirements that are
    not exact pins, for invalid PEP 440 versions and for duplicate packages.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # global option such as -r, -c or --index-url
        match = _PIN_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: expected an exact '==' pin, got {line!r}")
        version = match["version"]
        try:
            Version.parse(version)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
        name = normalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {number}: duplicate pin for {name!r}")
        hashes = tuple(sorted({found["hash"] for found in _HASH_RE.finditer(line)}))
        pins[name] = LockedPin(name=name, version=version, hashes=hashes)
    return dict(sorted(pins.items()))


def detect_drift(baseline: dict[str, LockedPin], candidate: dict[str, LockedPin]) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``candidate``."""
    changes: list[PinChange] = []
    for name in sorted(baseline.keys() | candidate.keys()):
        old, new = baseline.get(name), candidate.get(name)
        if old is None:
            assert new is not None
            changes.append(PinChange(name, "added", None, new.version, (), new.hashes))
            continue
        if new is None:
            changes.append(PinChange(name, "removed", old.version, None, old.hashes, ()))
            continue
        old_version, new_version = Version.parse(old.version), Version.parse(new.version)
        if new_version > old_version:
            kind: ChangeKind = "upgraded"
        elif new_version < old_version:
            kind = "downgraded"
        elif old.hashes != new.hashes:
            kind = "hash_mismatch"
        else:
            continue
        changes.append(PinChange(name, kind, old.version, new.version, old.hashes, new.hashes))
    return DriftReport(tuple(changes))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary plus a per-package table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.summary()
    lines.append(", ".join(f"{kind}: {counts[kind]}" for kind in CHANGE_KINDS))
    lines += ["", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"]
    for change in report.changes:
        old = change.old_version or "-"
        new = change.new_version or "-"
        if change.kind == "hash_mismatch":
            old = f"{old} ({len(change.old_hashes)} hashes)"
            new = f"{new} ({len(change.new_hashes)} hashes)"
        lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"
