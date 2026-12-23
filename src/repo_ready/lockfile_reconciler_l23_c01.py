"""Parse hash-pinned requirements lockfiles and report drift between two of them.

``parse_lockfile`` reads ``requirements.txt``-style text in which every
requirement is pinned with ``==`` (or ``===``) and may carry ``--hash``
options, line continuations, environment markers and ``#`` comments.

``detect_drift`` compares a locked baseline with the current lockfile and
classifies each changed package as ``added``, ``removed``, ``upgraded``,
``downgraded`` (by PEP 440 ordering) or ``hash-mismatch`` (same version but
both sides declare differing hash sets).  ``render_markdown`` and
``render_json`` produce deterministic reports sorted by package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Mapping

from repo_ready.semver_solver_l23_c01 import Version, canonicalize_name

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_COMMENT_RE = re.compile(r"(^|\s)#.*$")
_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>\S+)$"
)
_HASH_RE = re.compile(r"^[A-Za-z0-9]+:[0-9A-Fa-f]+$")


@dataclass(frozen=True)
class Pin:
    """One pinned requirement: canonical name, version, allowed hashes and source line."""

    name: str
    version: Version
    hashes: frozenset[str]
    line: int


@dataclass(frozen=True)
class DriftEntry:
    """A single package difference between the locked and current lockfiles."""

    name: str
    kind: str
    locked: Pin | None
    current: Pin | None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "locked_version": str(self.locked.version) if self.locked else None,
            "current_version": str(self.current.version) if self.current else None,
            "locked_hashes": sorted(self.locked.hashes) if self.locked else [],
            "current_hashes": sorted(self.current.hashes) if self.current else [],
        }


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Strip comments and join backslash continuations, keeping each line's starting number."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = _COMMENT_RE.sub("", raw).rstrip()
        continued = line.endswith("\\")
        buffer.append(line[:-1] if continued else line)
        if not continued:
            lines.append((start, " ".join(buffer).strip()))
            buffer = []
    if buffer:
        lines.append((start, " ".join(buffer).strip()))
    return [(number, line) for number, line in lines if line]


def _parse_hashes(tokens: list[str], number: int) -> frozenset[str]:
    hashes: set[str] = set()
    position = 0
    while position < len(tokens):
        token = tokens[position]
        if token == "--hash" and position + 1 < len(tokens):
            value = tokens[position + 1]
            position += 2
        elif token.startswith("--hash="):
            value = token[len("--hash="):]
            position += 1
        else:
            raise ValueError(f"line {number}: unsupported option {token!r}")
        if not _HASH_RE.match(value):
            raise ValueError(f"line {number}: malformed hash {value!r}")
        hashes.add(value.lower())
    return frozenset(hashes)


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Return the pins in ``text`` keyed by canonical package name, sorted by name.

    Global option lines (starting with ``-``) are skipped.  Raises
    ``ValueError`` naming the line for unpinned or malformed requirements,
    unknown per-requirement options, malformed hashes and duplicate packages.
    """
    pins: dict[str, Pin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement, *options = re.split(r"\s+(?=--)", line, maxsplit=1)
        match = _PIN_RE.match(requirement.split(";", 1)[0].strip())
        if match is None:
            raise ValueError(f"line {number}: expected an exact '==' pin, got {requirement!r}")
        try:
            version = Version.parse(match["version"])
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
        name = canonicalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {number}: duplicate pin for {name} (first on line {pins[name].line})")
        hashes = _parse_hashes(options[0].split() if options else [], number)
        pins[name] = Pin(name, version, hashes, number)
    return {name: pins[name] for name in sorted(pins)}


def detect_drift(locked: Mapping[str, Pin], current: Mapping[str, Pin]) -> list[DriftEntry]:
    """Classify every package that differs between ``locked`` and ``current``, sorted by name.

    Versions are compared by PEP 440 ordering, so ``1.0`` and ``1.0.0`` are
    the same pin.  A hash mismatch is reported only when the versions are
    equal and both sides declare hashes that differ.
    """
    entries: list[DriftEntry] = []
    for name in sorted(set(locked) | set(current)):
        old, new = locked.get(name), current.get(name)
        if old is None:
            kind = ADDED
        elif new is None:
            kind = REMOVED
        elif new.version > old.version:
            kind = UPGRADED
        elif new.version < old.version:
            kind = DOWNGRADED
        elif old.hashes and new.hashes and old.hashes != new.hashes:
            kind = HASH_MISMATCH
        else:
            continue
        entries.append(DriftEntry(name, kind, old, new))
    return entries


def reconcile(locked_text: str, current_text: str) -> list[DriftEntry]:
    """Parse both lockfile texts and return their drift entries."""
    return detect_drift(parse_lockfile(locked_text), parse_lockfile(current_text))


def summarize(entries: list[DriftEntry]) -> dict[str, int]:
    """Count entries per drift kind, listing every kind (zero counts included)."""
    return {kind: sum(entry.kind == kind for entry in entries) for kind in KINDS}


def render_json(entries: list[DriftEntry]) -> str:
    """Render a JSON drift report with entries sorted by package name."""
    report = {
        "summary": summarize(entries),
        "entries": [entry.to_dict() for entry in sorted(entries, key=lambda entry: entry.name)],
    }
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_markdown(entries: list[DriftEntry]) -> str:
    """Render a Markdown drift report with a summary line and a table sorted by package name."""
    counts = summarize(entries)
    lines = [
        "# Lockfile drift report",
        "",
        "Summary: " + ", ".join(f"{counts[kind]} {kind}" for kind in KINDS),
        "",
    ]
    if not entries:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += ["| Package | Change | Locked | Current |", "| --- | --- | --- | --- |"]
    for entry in sorted(entries, key=lambda entry: entry.name):
        locked = str(entry.locked.version) if entry.locked else "-"
        current = str(entry.current.version) if entry.current else "-"
        lines.append(f"| {entry.name} | {entry.kind} | {locked} | {current} |")
    return "\n".join(lines) + "\n"
