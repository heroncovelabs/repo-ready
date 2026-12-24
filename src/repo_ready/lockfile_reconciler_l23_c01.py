"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt``-style file where every entry is an
exact ``name==version`` pin, optionally followed by ``--hash=algo:digest``
options, extras (``name[extra]==...``) or an environment marker after
``;``.  Comments, blank lines, ``\\`` line continuations and pip options
(lines starting with ``-``) are understood.

:func:`detect_drift` compares a baseline lock against a current one and
classifies every differing pin as added, removed, upgraded, downgraded or
hash-mismatched (same version, different hash set).  Versions are compared
with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are the same pin.  Reports
render deterministically to Markdown or JSON, sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_c01 import Version, canonicalize_name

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

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile."""

    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinChange:
    """A single pin that differs between the baseline and current lockfile."""

    name: str
    kind: ChangeKind
    old: LockedPin | None
    new: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": str(self.old.version) if self.old else None,
            "new_version": str(self.new.version) if self.new else None,
            "old_hashes": sorted(self.old.hashes) if self.old else [],
            "new_hashes": sorted(self.new.hashes) if self.new else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All pin changes, sorted by package name."""

    changes: tuple[PinChange, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        kinds: tuple[ChangeKind, ...] = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")
        return {kind: sum(change.kind == kind for change in self.changes) for kind in kinds}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer, start = "", 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        if buffer.strip():
            lines.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        lines.append((start, buffer.strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile text into pins keyed by canonical package name.

    Raises :class:`ValueError` for entries that are not exact ``==`` pins and
    for packages pinned more than once.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        match = _PIN_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        name = canonicalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {number}: duplicate pin for {name!r}")
        try:
            version = Version.parse(match["version"])
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
        hashes = frozenset(hash_.lower() for hash_ in _HASH_RE.findall(line))
        pins[name] = LockedPin(name, version, hashes)
    return pins


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``current``.

    A version change is reported as upgraded or downgraded (a new hash set is
    expected then); an unchanged version whose hash sets differ is reported as
    a hash mismatch.
    """
    changes: list[PinChange] = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        if old is None:
            changes.append(PinChange(name, "added", None, new))
        elif new is None:
            changes.append(PinChange(name, "removed", old, None))
        elif new.version > old.version:
            changes.append(PinChange(name, "upgraded", old, new))
        elif new.version < old.version:
            changes.append(PinChange(name, "downgraded", old, new))
        elif new.hashes != old.hashes:
            changes.append(PinChange(name, "hash_mismatch", old, new))
    return DriftReport(tuple(changes))


def render_json(report: DriftReport) -> str:
    """Render the report as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.counts(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown summary followed by a pin table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{kind}: {count}" for kind, count in report.counts().items())
    lines += [f"Summary: {summary}", "", "| Package | Change | Locked | Current |", "| --- | --- | --- | --- |"]
    for change in report.changes:
        old = str(change.old.version) if change.old else "-"
        new = str(change.new.version) if change.new else "-"
        lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"
