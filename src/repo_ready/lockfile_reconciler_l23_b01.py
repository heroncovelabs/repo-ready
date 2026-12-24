"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a pip-style ``requirements.txt`` where every requirement is an
exact ``name==version`` pin, optionally followed by ``--hash=algo:digest``
options and continued over several lines with a trailing backslash::

    requests==2.31.0 \\
        --hash=sha256:...
    urllib3==2.2.1 ; python_version >= "3.8"

Comments, blank lines and global options (``-i``, ``--index-url`` ...) are
ignored; environment markers after ``;`` are dropped.

:func:`detect_drift` compares a baseline lockfile with a candidate one and
classifies each differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different hashes).
Reports render deterministically to Markdown or JSON, sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .semver_solver_l23_b01 import Version, normalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftReport",
    "LockfileError",
    "Pin",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*==\s*(?P<version>[^\s;]+)$")
_HASH_RE = re.compile(r"--hash[=\s]\s*([A-Za-z0-9]+:[A-Za-z0-9]+)")


class LockfileError(ValueError):
    """Raised for lockfile lines that are not exact pins."""


@dataclass(frozen=True)
class Pin:
    """One locked package: normalised name, exact version and allowed hashes."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinChange:
    """A single drifted package between the baseline and candidate lockfiles."""

    name: str
    kind: str
    old_version: str | None = None
    new_version: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old_version,
            "new_version": self.new_version,
        }


@dataclass(frozen=True)
class DriftReport:
    """All pin changes, sorted by package name."""

    changes: tuple[PinChange, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "changes", tuple(sorted(self.changes, key=lambda change: change.name)))

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in DRIFT_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations and strip comments, keeping start line numbers."""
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


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into pins keyed by normalised package name."""
    pins: dict[str, Pin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement = re.split(r"\s--|;", line, maxsplit=1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        try:
            Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(f"line {number}: {exc}") from None
        pins[name] = Pin(name, match["version"], frozenset(_HASH_RE.findall(line)))
    return pins


def detect_drift(baseline: Mapping[str, Pin], candidate: Mapping[str, Pin]) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``candidate``.

    Versions are compared by PEP 440 ordering, so ``1.0`` and ``1.0.0`` are
    the same pin.  A hash mismatch is only reported when both sides record
    hashes for the same version and the sets differ.
    """
    changes: list[PinChange] = []
    for name in sorted(baseline.keys() | candidate.keys()):
        old, new = baseline.get(name), candidate.get(name)
        if old is None:
            changes.append(PinChange(name, "added", new_version=new.version))
        elif new is None:
            changes.append(PinChange(name, "removed", old_version=old.version))
        else:
            old_version, new_version = Version.parse(old.version), Version.parse(new.version)
            if new_version > old_version:
                kind = "upgraded"
            elif new_version < old_version:
                kind = "downgraded"
            elif old.hashes and new.hashes and old.hashes != new.hashes:
                kind = "hash-mismatch"
            else:
                continue
            changes.append(PinChange(name, kind, old.version, new.version))
    return DriftReport(tuple(changes))


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary followed by a table of changes."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    lines.append(", ".join(f"{kind}: {counts[kind]}" for kind in DRIFT_KINDS))
    lines.extend(["", "| Package | Change | Old | New |", "| --- | --- | --- | --- |"])
    for change in report.changes:
        lines.append(
            f"| {change.name} | {change.kind} | {change.old_version or '-'} | {change.new_version or '-'} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.counts(),
        "changes": [change.to_dict() for change in report.changes],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
