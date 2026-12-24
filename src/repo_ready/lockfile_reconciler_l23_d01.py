"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles in which
every requirement is an exact pin (``name==version`` or ``name===version``),
optionally followed by extras, environment markers, ``--hash`` options and
``\\`` line continuations.  Comments and option lines such as ``-i URL`` are
ignored.

:func:`detect_drift` compares a baseline lockfile with a current one and
classifies each differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch``.  A hash mismatch is reported when a
package keeps the same version but both sides list hashes and the hash sets
differ.  :func:`render_markdown` and :func:`render_json` render the report
deterministically, sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_d01 import InvalidVersion, Version, canonicalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftReport",
    "LockedPin",
    "LockfileParseError",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DriftKind = Literal["added", "removed", "upgraded", "downgraded", "hash_mismatch"]
DRIFT_KINDS: tuple[DriftKind, ...] = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>\S+)")
_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>\S+)"
)


class LockfileParseError(ValueError):
    """Raised when a lockfile line is not an exact, well-formed pin."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinChange:
    name: str
    kind: DriftKind
    baseline: LockedPin | None
    current: LockedPin | None


@dataclass(frozen=True)
class DriftReport:
    changes: tuple[PinChange, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in DRIFT_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and strip comments, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = _COMMENT_RE.sub("", raw).rstrip()
        if line.endswith("\\"):
            buffer.append(line[:-1])
            continue
        buffer.append(line)
        lines.append((start, " ".join(buffer).strip()))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer).strip()))
    return [(number, line) for number, line in lines if line]


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Return ``{canonical name: LockedPin}`` for every pin in ``text``."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        hashes = frozenset(match["hash"] for match in _HASH_RE.finditer(line))
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        if requirement.startswith("-"):
            continue
        match = _PIN_RE.fullmatch(requirement)
        if match is None:
            raise LockfileParseError(f"line {number}: expected an exact pin 'name==version', got {requirement!r}")
        try:
            version = Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: {exc}") from exc
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = LockedPin(name, version, hashes)
    return pins


def _classify(baseline: LockedPin, current: LockedPin) -> DriftKind | None:
    if current.version > baseline.version:
        return "upgraded"
    if current.version < baseline.version:
        return "downgraded"
    if baseline.hashes and current.hashes and baseline.hashes != current.hashes:
        return "hash_mismatch"
    return None


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Classify how ``current`` pins differ from ``baseline`` pins."""
    changes: list[PinChange] = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        if old is None:
            kind: DriftKind | None = "added"
        elif new is None:
            kind = "removed"
        else:
            kind = _classify(old, new)
        if kind is not None:
            changes.append(PinChange(name, kind, old, new))
    return DriftReport(tuple(changes))


def _version_text(pin: LockedPin | None) -> str | None:
    return None if pin is None else str(pin.version)


def _sorted_changes(report: DriftReport) -> list[PinChange]:
    return sorted(report.changes, key=lambda change: change.name)


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
    else:
        lines.append("| Package | Change | Baseline | Current |")
        lines.append("| --- | --- | --- | --- |")
        for change in _sorted_changes(report):
            old = _version_text(change.baseline) or "-"
            new = _version_text(change.current) or "-"
            lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items())
    lines.extend(["", f"Summary: {summary}"])
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON sorted by package name."""
    payload = {
        "changes": [
            {
                "name": change.name,
                "change": change.kind,
                "baseline": _version_text(change.baseline),
                "current": _version_text(change.current),
                "baseline_hashes": sorted(change.baseline.hashes) if change.baseline else [],
                "current_hashes": sorted(change.current.hashes) if change.current else [],
            }
            for change in _sorted_changes(report)
        ],
        "summary": report.counts(),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
