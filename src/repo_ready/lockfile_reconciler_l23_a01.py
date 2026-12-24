"""Parse ``requirements``-style lockfiles and report drift between two of them.

A lockfile pins every package exactly (``name==version``), optionally followed
by ``--hash=algo:digest`` options, which may sit on backslash-continued lines.
Comments, blank lines, pip options (``-r``, ``--index-url`` ...), extras and
environment markers are tolerated.  Names are normalised per PEP 503 and
versions are compared with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are the
same pin.

:func:`detect_drift` classifies each differing package as ``added``,
``removed``, ``upgraded``, ``downgraded`` or ``hash-mismatch`` (same version,
different recorded hashes).  Hashes are only compared when both lockfiles
record them for the package.  Reports render deterministically to Markdown or
JSON, ordered by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_a01 import Version, canonicalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockfileError",
    "LockedPin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)"
    r"\s*(?:;.*)?$"
)
_OPTION_SPLIT_RE = re.compile(r"\s+--")
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")


class LockfileError(ValueError):
    """Raised for lockfile lines that are not exact pins."""


@dataclass(frozen=True)
class LockedPin:
    """One pinned package; ``hashes`` holds ``algo:digest`` strings."""

    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """A package whose pin differs between the old and new lockfile."""

    name: str
    change: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """Drift entries sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def summary(self) -> dict[str, int]:
        return {kind: sum(entry.change == kind for entry in self.entries) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations and strip comments, keeping line numbers."""
    lines: list[tuple[int, str]] = []
    buffer, start = "", 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not buffer:
            start = number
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
    """Parse lockfile ``text`` into pins keyed by canonical package name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        match = _PIN_RE.match(_OPTION_SPLIT_RE.split(line, maxsplit=1)[0])
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        try:
            version = Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(f"line {number}: {exc}") from None
        hashes = frozenset(_HASH_RE.findall(line))
        pins[name] = LockedPin(name, version, hashes)
    return pins


def _classify(old: LockedPin, new: LockedPin) -> str | None:
    if new.version > old.version:
        return "upgraded"
    if new.version < old.version:
        return "downgraded"
    if old.hashes and new.hashes and old.hashes != new.hashes:
        return "hash-mismatch"
    return None


def detect_drift(old: Mapping[str, LockedPin], new: Mapping[str, LockedPin]) -> DriftReport:
    """Compare two parsed lockfiles; ``old`` is the baseline."""
    entries: list[DriftEntry] = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before is None:
            change: str | None = "added"
        elif after is None:
            change = "removed"
        else:
            change = _classify(before, after)
        if change is None:
            continue
        entries.append(
            DriftEntry(
                name=name,
                change=change,
                old_version=None if before is None else str(before.version),
                new_version=None if after is None else str(after.version),
                old_hashes=() if before is None else tuple(sorted(before.hashes)),
                new_hashes=() if after is None else tuple(sorted(after.hashes)),
            )
        )
    return DriftReport(tuple(entries))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "changes": [
            {
                "name": entry.name,
                "change": entry.change,
                "old_version": entry.old_version,
                "new_version": entry.new_version,
                "old_hashes": list(entry.old_hashes),
                "new_hashes": list(entry.new_hashes),
            }
            for entry in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary plus a per-package table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        return "\n".join([*lines, "No drift detected.", ""])
    counts = ", ".join(f"{kind}: {count}" for kind, count in report.summary().items())
    lines += [f"Summary: {counts}", "", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"]
    for entry in report.entries:
        old, new = entry.old_version or "-", entry.new_version or "-"
        lines.append(f"| {entry.name} | {entry.change} | {old} | {new} |")
    return "\n".join([*lines, ""])
