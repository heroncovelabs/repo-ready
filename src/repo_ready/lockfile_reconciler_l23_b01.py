"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt`` style file in which every requirement is
pinned with ``==`` and may carry ``--hash=algo:digest`` options, possibly on
backslash-continued lines.  Comments, blank lines, environment markers and
other pip options (``--index-url``, ``-r``...) are ignored.

:func:`detect_drift` classifies each package as ``added``, ``removed``,
``upgraded``, ``downgraded`` or ``hash_mismatch`` (same version, different
hashes, when both sides record hashes).  Versions are compared with PEP 440
precedence, so ``1.0`` and ``1.0.0`` are the same pin.  Reports render to
Markdown or JSON, always sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_b01 import Version, normalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "PinDrift",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DriftKind = Literal["added", "removed", "upgraded", "downgraded", "hash_mismatch"]
DRIFT_KINDS: tuple[DriftKind, ...] = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")
_PIN_RE = re.compile(r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>\S+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact ``name==version`` pin."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: Version
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinDrift:
    name: str
    kind: DriftKind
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
    changes: tuple[PinDrift, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def summary(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in DRIFT_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations, returning ``(first line number, content)`` pairs."""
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
        lines.append((start, " ".join(buffer)))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer)))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into ``{normalised name: LockedPin}`` sorted by name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        hashes = tuple(sorted(set(_HASH_RE.findall(line))))
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        if not requirement:
            if hashes:
                raise LockfileError(f"line {number}: --hash without a requirement")
            continue
        if requirement.startswith("-"):
            continue
        match = _PIN_RE.fullmatch(requirement)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin, got {requirement!r}")
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        try:
            version = Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(f"line {number}: {exc}") from None
        pins[name] = LockedPin(name, version, hashes)
    return dict(sorted(pins.items()))


def detect_drift(old: dict[str, LockedPin], new: dict[str, LockedPin]) -> DriftReport:
    """Compare two parsed lockfiles and classify every changed pin."""
    changes: list[PinDrift] = []
    for name in sorted(old.keys() | new.keys()):
        if name not in old:
            added = new[name]
            changes.append(PinDrift(name, "added", None, str(added.version), (), added.hashes))
            continue
        if name not in new:
            removed = old[name]
            changes.append(PinDrift(name, "removed", str(removed.version), None, removed.hashes, ()))
            continue
        before, after = old[name], new[name]
        if after.version > before.version:
            kind: DriftKind = "upgraded"
        elif after.version < before.version:
            kind = "downgraded"
        elif before.hashes and after.hashes and before.hashes != after.hashes:
            kind = "hash_mismatch"
        else:
            continue
        changes.append(
            PinDrift(name, kind, str(before.version), str(after.version), before.hashes, after.hashes)
        )
    return DriftReport(tuple(changes))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "changes": [change.to_dict() for change in report.changes],
        "summary": report.summary(),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table followed by a summary line."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += ["| Package | Change | Old | New |", "| --- | --- | --- | --- |"]
    for change in report.changes:
        lines.append(
            f"| {change.name} | {change.kind} | {change.old_version or '-'} | {change.new_version or '-'} |"
        )
    counts = ", ".join(f"{count} {kind}" for kind, count in report.summary().items() if count)
    lines += ["", f"Summary: {counts}."]
    return "\n".join(lines) + "\n"
