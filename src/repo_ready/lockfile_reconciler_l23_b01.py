"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt``-style file in which every requirement is
an exact ``name==version`` pin, optionally followed by ``--hash=algo:digest``
options (possibly on backslash-continued lines) and an environment marker::

    requests==2.31.0 \\
        --hash=sha256:aaaa \\
        --hash=sha256:bbbb
    urllib3==2.0.7 ; python_version >= "3.8"

:func:`detect_drift` compares a baseline lockfile with a candidate one and
classifies each changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different recorded
hashes).  Versions are compared with PEP 440 semantics, so ``1.0`` and
``1.0.0`` count as the same pin.  Reports render deterministically to Markdown
or JSON with entries sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from repo_ready.semver_solver_l23_b01 import InvalidVersion, Version, normalize_name

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
DRIFT_KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)\s*$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Fa-f0-9]+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact, valid pin."""


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: str
    hashes: tuple[str, ...] = ()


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

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        return {kind: sum(entry.kind == kind for entry in self.entries) for kind in DRIFT_KINDS}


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


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Return the pins of a lockfile keyed by normalised package name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # global options such as --index-url or -r
        hashes = tuple(sorted(match["hash"].lower() for match in _HASH_RE.finditer(line)))
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        match = _PIN_RE.match(requirement)
        if not match:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin: {line!r}")
        try:
            Version.parse(match["version"])
        except InvalidVersion as exc:
            raise LockfileError(f"line {number}: {exc}") from exc
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name}")
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


def detect_drift(baseline: dict[str, LockedPin], candidate: dict[str, LockedPin]) -> DriftReport:
    """Classify every pin that differs between ``baseline`` and ``candidate``.

    A hash mismatch is reported only when the version is unchanged and both
    sides record hashes; a side without hashes cannot be verified.
    """
    entries: list[DriftEntry] = []
    for name in sorted(baseline.keys() | candidate.keys()):
        old, new = baseline.get(name), candidate.get(name)
        if old is None:
            entries.append(DriftEntry(name, ADDED, None, new.version, (), new.hashes))
            continue
        if new is None:
            entries.append(DriftEntry(name, REMOVED, old.version, None, old.hashes, ()))
            continue
        old_version, new_version = Version.parse(old.version), Version.parse(new.version)
        if new_version > old_version:
            kind = UPGRADED
        elif new_version < old_version:
            kind = DOWNGRADED
        elif old.hashes and new.hashes and old.hashes != new.hashes:
            kind = HASH_MISMATCH
        else:
            continue
        entries.append(DriftEntry(name, kind, old.version, new.version, old.hashes, new.hashes))
    return DriftReport(tuple(entries))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, pretty-printed JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.counts(),
        "entries": [entry.to_dict() for entry in sorted(report.entries, key=lambda e: e.name)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary plus a table of drifted pins."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    lines.append(", ".join(f"{kind}: {counts[kind]}" for kind in DRIFT_KINDS))
    lines += ["", "| Package | Change | Baseline | Candidate |", "| --- | --- | --- | --- |"]
    for entry in sorted(report.entries, key=lambda e: e.name):
        lines.append(
            f"| {entry.name} | {entry.kind} | {entry.old_version or '-'} | {entry.new_version or '-'} |"
        )
    return "\n".join(lines) + "\n"
