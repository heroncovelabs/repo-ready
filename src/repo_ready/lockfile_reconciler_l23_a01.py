"""Parse pinned requirements lockfiles and reconcile drift between two of them.

:func:`parse_lockfile` understands the ``pip-compile`` / ``pip --require-hashes``
style::

    requests==2.31.0 \\
        --hash=sha256:aaaa... \\
        --hash=sha256:bbbb...
    idna==3.6 ; python_version >= "3.8" --hash=sha256:cccc...

Comments, blank lines, backslash continuations, environment markers and
option lines (``-r``, ``--index-url`` ...) are handled; unpinned or otherwise
unparseable requirement lines are recorded in :attr:`Lockfile.errors`.

:func:`reconcile` compares a *baseline* lock with a *current* one and
classifies every package as ``added``, ``removed``, ``upgraded``,
``downgraded``, ``hash-mismatch`` (same version, different hash set) or
``unchanged``.  Versions are ordered with the PEP 440 rules from
:mod:`repo_ready.semver_solver_l23_a01`.

:func:`render_markdown` and :func:`render_json` produce byte-for-byte
deterministic reports, always sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_a01 import InvalidVersion, Version, normalize_name

__all__ = [
    "ADDED",
    "DOWNGRADED",
    "DriftEntry",
    "DriftReport",
    "HASH_MISMATCH",
    "LockEntry",
    "Lockfile",
    "REMOVED",
    "UNCHANGED",
    "UPGRADED",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
UNCHANGED = "unchanged"
DRIFT_KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>[^\s;\\]+)\s*(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[0-9A-Fa-f]+)")


@dataclass(frozen=True)
class LockEntry:
    """One pinned package from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()
    marker: str = ""
    line: int = 0


@dataclass
class Lockfile:
    entries: dict[str, LockEntry] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw
        if not buffer:
            start = number
        # Strip comments (a '#' at line start or preceded by whitespace).
        line = re.sub(r"(^|\s)#.*$", "", line)
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(stripped)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            yield start, joined
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            yield start, joined


def parse_lockfile(text: str) -> Lockfile:
    """Parse a hashed requirements lockfile into a :class:`Lockfile`."""
    lock = Lockfile()
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # option lines such as -r, -c, --index-url
        match = _PIN_RE.match(line)
        if match is None:
            lock.errors.append(f"line {number}: not an exact pin: {line}")
            continue
        name = normalize_name(match.group("name"))
        version = match.group("version")
        try:
            Version.parse(version)
        except InvalidVersion:
            lock.errors.append(f"line {number}: invalid version {version!r} for {name}")
            continue
        rest = match.group("rest")
        hashes = frozenset(
            f"{m.group('algo').lower()}:{m.group('digest').lower()}" for m in _HASH_RE.finditer(rest)
        )
        marker = ""
        if rest.startswith(";"):
            marker = _HASH_RE.sub("", rest[1:]).strip()
        if name in lock.entries:
            lock.errors.append(f"line {number}: duplicate pin for {name}")
            continue
        lock.entries[name] = LockEntry(name, version, hashes, marker, number)
    return lock


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: str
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
    entries: tuple[DriftEntry, ...]

    def by_kind(self, kind: str) -> list[DriftEntry]:
        return [entry for entry in self.entries if entry.kind == kind]

    @property
    def drifted(self) -> list[DriftEntry]:
        return [entry for entry in self.entries if entry.kind != UNCHANGED]

    @property
    def has_drift(self) -> bool:
        return bool(self.drifted)

    def summary(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in (*DRIFT_KINDS, UNCHANGED)}


def _as_lock(value: Lockfile | str) -> Lockfile:
    return parse_lockfile(value) if isinstance(value, str) else value


def reconcile(baseline: Lockfile | str, current: Lockfile | str) -> DriftReport:
    """Classify each package's drift from ``baseline`` to ``current``."""
    old, new = _as_lock(baseline).entries, _as_lock(current).entries
    entries: list[DriftEntry] = []
    for name in sorted(set(old) | set(new)):
        before, after = old.get(name), new.get(name)
        old_hashes = tuple(sorted(before.hashes)) if before else ()
        new_hashes = tuple(sorted(after.hashes)) if after else ()
        if before is None:
            kind = ADDED
        elif after is None:
            kind = REMOVED
        else:
            old_v, new_v = Version.parse(before.version), Version.parse(after.version)
            if new_v > old_v:
                kind = UPGRADED
            elif new_v < old_v:
                kind = DOWNGRADED
            elif before.hashes != after.hashes:
                kind = HASH_MISMATCH
            else:
                kind = UNCHANGED
        entries.append(
            DriftEntry(
                name,
                kind,
                before.version if before else None,
                after.version if after else None,
                old_hashes,
                new_hashes,
            )
        )
    return DriftReport(tuple(entries))


def render_json(report: DriftReport, *, include_unchanged: bool = False) -> str:
    """Render ``report`` as stable, sorted, indented JSON."""
    rows = report.entries if include_unchanged else tuple(report.drifted)
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "packages": [entry.to_dict() for entry in sorted(rows, key=lambda e: e.name)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    return "-" if value is None else value.replace("|", "\\|")


def render_markdown(report: DriftReport, *, include_unchanged: bool = False) -> str:
    """Render ``report`` as a Markdown table sorted by package name."""
    rows = report.entries if include_unchanged else tuple(report.drifted)
    summary = report.summary()
    lines = ["# Lockfile drift report", ""]
    lines.append(
        "Summary: " + ", ".join(f"{summary[kind]} {kind}" for kind in (*DRIFT_KINDS, UNCHANGED))
    )
    lines.append("")
    if not rows:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append("| Package | Change | Baseline | Current |")
    lines.append("| --- | --- | --- | --- |")
    for entry in sorted(rows, key=lambda e: e.name):
        lines.append(
            f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.old_version)} | {_cell(entry.new_version)} |"
        )
    return "\n".join(lines) + "\n"
