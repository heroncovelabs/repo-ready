"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt``-style file in which every requirement is
an exact ``name==version`` pin, optionally followed by environment markers
and ``--hash=algo:digest`` options (backslash continuations are joined)::

    requests==2.32.0 \\
        --hash=sha256:...

Comments, blank lines and pip option lines (``-r``, ``--index-url``, ...) are
ignored.  :func:`detect_drift` compares a baseline lockfile with a current
one and classifies every changed pin as added, removed, upgraded, downgraded
or hash-mismatched (same version, different hash set).  Versions compare
under PEP 440, so ``1.0`` and ``1.0.0`` are the same pin.  Reports render as
Markdown or JSON, always sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import InvalidVersion, Version, canonicalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftReport",
    "LockfileParseError",
    "PinChange",
    "PinnedRequirement",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")

_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9_]+:[A-Fa-f0-9]+)")
_COMMENT_RE = re.compile(r"(^|\s)#.*$")


class LockfileParseError(ValueError):
    """Raised for lockfile lines that are not exact, well-formed pins."""


@dataclass(frozen=True)
class PinnedRequirement:
    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinChange:
    name: str
    kind: str
    old: PinnedRequirement | None
    new: PinnedRequirement | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "change": self.kind,
            "old_version": str(self.old.version) if self.old else None,
            "new_version": str(self.new.version) if self.new else None,
            "old_hashes": sorted(self.old.hashes) if self.old else [],
            "new_hashes": sorted(self.new.hashes) if self.new else [],
        }


@dataclass(frozen=True)
class DriftReport:
    changes: tuple[PinChange, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def summary(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Strip comments and join backslash continuations, keeping start line numbers."""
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
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer and (joined := " ".join(part.strip() for part in buffer).strip()):
        lines.append((start, joined))
    return lines


def parse_lockfile(text: str) -> dict[str, PinnedRequirement]:
    """Parse lockfile ``text`` into pins keyed by canonical (PEP 503) name."""
    pins: dict[str, PinnedRequirement] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        match = _PIN_RE.match(line)
        if match is None:
            raise LockfileParseError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(f"line {number}: duplicate pin for {name!r}")
        try:
            version = Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileParseError(f"line {number}: {exc}") from exc
        hashes = frozenset(found["hash"].lower() for found in _HASH_RE.finditer(line))
        pins[name] = PinnedRequirement(name, version, hashes)
    return pins


def _classify(old: PinnedRequirement | None, new: PinnedRequirement | None) -> str | None:
    if old is None:
        return "added"
    if new is None:
        return "removed"
    if new.version > old.version:
        return "upgraded"
    if new.version < old.version:
        return "downgraded"
    if new.hashes != old.hashes:
        return "hash_mismatch"
    return None


def detect_drift(
    baseline: Mapping[str, PinnedRequirement],
    current: Mapping[str, PinnedRequirement],
) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``current``."""
    changes = []
    for name in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            changes.append(PinChange(name, kind, old, new))
    return DriftReport(tuple(changes))


def render_json(report: DriftReport) -> str:
    payload = {
        "drift": report.has_drift,
        "summary": report.summary(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append(", ".join(f"{count} {kind.replace('_', ' ')}" for kind, count in report.summary().items()))
    lines.extend(["", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"])
    for change in report.changes:
        old = str(change.old.version) if change.old else "-"
        new = str(change.new.version) if change.new else "-"
        lines.append(f"| {change.name} | {change.kind.replace('_', ' ')} | {old} | {new} |")
    return "\n".join(lines) + "\n"
