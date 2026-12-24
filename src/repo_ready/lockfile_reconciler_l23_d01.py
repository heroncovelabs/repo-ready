"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.lock``-style text: one
``name==version`` pin per logical line, optionally followed by
``--hash=algo:digest`` options, with ``\\`` line continuations, ``#``
comments, extras (``name[extra]``) and environment markers (``; ...``).
Option lines such as ``--index-url`` are skipped.  Names are normalized per
PEP 503; a requirement that is not an exact ``==`` pin, or a package pinned
twice, raises :class:`LockfileError` naming the offending line.

:func:`detect_drift` compares a baseline lock against a current one and
classifies every difference as one of :data:`DRIFT_KINDS`:

- ``"added"``: pinned only in the current lock;
- ``"removed"``: pinned only in the baseline;
- ``"upgraded"`` / ``"downgraded"``: pinned to a higher / lower PEP 440
  version in the current lock;
- ``"hash-mismatch"``: same version but a different set of hashes.

Versions are compared with :class:`~repo_ready.semver_solver_l23_d01.Version`,
so ``1.0`` and ``1.0.0`` are the same pin.  Records are sorted by package name
and :func:`render_markdown` / :func:`render_json` render them deterministically.

Only the standard library is used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .semver_solver_l23_d01 import Version, canonicalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftEntry",
    "LockfileError",
    "Pin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)\s*(?:;.*)?$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not a valid exact pin."""


@dataclass(frozen=True)
class Pin:
    """One locked package: normalized name, version string and hashes."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """One package whose current pin differs from the baseline.

    ``old`` is the baseline pin and ``new`` the current one; either is
    ``None`` for added and removed packages respectively.
    """

    name: str
    kind: str
    old: Pin | None
    new: Pin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old.version if self.old else None,
            "new_version": self.new.version if self.new else None,
            "old_hashes": sorted(self.old.hashes) if self.old else [],
            "new_hashes": sorted(self.new.hashes) if self.new else [],
        }


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into ``{normalized name: Pin}`` sorted by name."""
    pins: dict[str, Pin] = {}
    for lineno, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        hashes = frozenset(_HASH_RE.findall(line))
        requirement = _HASH_RE.sub("", line).strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileError(f"line {lineno}: expected an exact 'name==version' pin")
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {lineno}: duplicate pin for {name}")
        try:
            Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(f"line {lineno}: {exc}") from None
        pins[name] = Pin(name, match["version"], hashes)
    return dict(sorted(pins.items()))


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and drop comments and blank lines.

    Each logical line is paired with the 1-based number of its first line.
    """
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        content = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        continued = content.endswith("\\")
        buffer.append(content[:-1] if continued else content)
        if continued:
            continue
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            lines.append((start, joined))
    return lines


def detect_drift(
    baseline: Mapping[str, Pin], current: Mapping[str, Pin]
) -> list[DriftEntry]:
    """Classify every difference between two parsed locks, sorted by name."""
    entries: list[DriftEntry] = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        if old is None:
            entries.append(DriftEntry(name, "added", None, new))
        elif new is None:
            entries.append(DriftEntry(name, "removed", old, None))
        else:
            old_version, new_version = Version.parse(old.version), Version.parse(new.version)
            if new_version > old_version:
                entries.append(DriftEntry(name, "upgraded", old, new))
            elif new_version < old_version:
                entries.append(DriftEntry(name, "downgraded", old, new))
            elif old.hashes != new.hashes:
                entries.append(DriftEntry(name, "hash-mismatch", old, new))
    return entries


def _summary(entries: list[DriftEntry]) -> dict[str, int]:
    return {kind: sum(entry.kind == kind for entry in entries) for kind in DRIFT_KINDS}


def render_json(entries: list[DriftEntry]) -> str:
    """Render drift as indented JSON with sorted keys and name-sorted entries."""
    ordered = sorted(entries, key=lambda entry: entry.name)
    report = {
        "drift": [entry.to_dict() for entry in ordered],
        "summary": _summary(ordered),
    }
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_markdown(entries: list[DriftEntry]) -> str:
    """Render drift as a Markdown summary plus a name-sorted table."""
    ordered = sorted(entries, key=lambda entry: entry.name)
    lines = ["# Lockfile drift report", ""]
    if not ordered:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = _summary(ordered)
    lines.append(", ".join(f"{kind}: {summary[kind]}" for kind in DRIFT_KINDS))
    lines += ["", "| Package | Change | Locked | Current |", "| --- | --- | --- | --- |"]
    for entry in ordered:
        locked = entry.old.version if entry.old else "-"
        current = entry.new.version if entry.new else "-"
        lines.append(f"| {entry.name} | {entry.kind} | {locked} | {current} |")
    return "\n".join(lines) + "\n"
