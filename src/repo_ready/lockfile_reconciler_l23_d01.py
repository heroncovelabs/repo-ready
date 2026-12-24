"""Parse requirements lockfiles and reconcile drift between two snapshots.

A lockfile is a ``requirements.txt``-style file of exact pins::

    name==1.2.3 \\
        --hash=sha256:abc... \\
        --hash=sha256:def...

Comment lines (``#``), blank lines and trailing ``\\`` continuations are
accepted.  Only ``==`` pins are allowed; anything else is a
:class:`LockfileError`.

:func:`reconcile` compares a current lockfile with a desired one and
classifies every package as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch`` (same version, different hash set).
:func:`render_markdown` and :func:`render_json` produce deterministic reports
sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_d01 import Version, VersionError, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[^\s\\;]+)$")
_HASH_RE = re.compile(r"^--hash=(?P<algo>[a-z0-9]+):(?P<digest>[0-9a-fA-F]+)$")
_SEPARATOR_RE = re.compile(r"[-_.]+")

KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")


class LockfileError(ValueError):
    """Raised for malformed lockfile text or invalid pin data."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of ``name``."""
    return _SEPARATOR_RE.sub("-", name).lower()


@dataclass(frozen=True)
class LockedPin:
    """One exact pin, with its hashes sorted for deterministic comparison."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise LockfileError("pin name must be a non-empty string")
        try:
            parse_version(self.version)
        except (VersionError, TypeError) as exc:
            raise LockfileError(f"invalid version for {self.name}: {self.version!r}") from exc
        object.__setattr__(self, "hashes", tuple(sorted(set(self.hashes))))


@dataclass(frozen=True)
class DriftEntry:
    """A single classified difference between two lockfiles."""

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by normalised name."""

    entries: tuple[DriftEntry, ...] = field(default=())

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        if kind not in KINDS:
            raise ValueError(f"unknown drift kind: {kind!r}")
        return tuple(entry for entry in self.entries if entry.kind == kind)


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile text into pins keyed by normalised name.

    Raises :class:`LockfileError` for non-string input, unsupported lines,
    malformed hashes, duplicate packages or a hash line with no pin.
    """
    if not isinstance(text, str):
        raise LockfileError(f"lockfile text must be a string, got {type(text).__name__}")
    logical: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not buffer and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            buffer += line[:-1].strip() + " "
            continue
        buffer += line
        logical.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        logical.append(buffer.strip())

    pins: dict[str, LockedPin] = {}
    current: tuple[str, str, list[str]] | None = None
    records: list[tuple[str, str, list[str]]] = []
    for item in logical:
        if item.startswith("--hash"):
            if current is None:
                raise LockfileError(f"hash line without a preceding pin: {item!r}")
            for token in item.split():
                if _HASH_RE.match(token) is None:
                    raise LockfileError(f"malformed hash option: {token!r}")
                current[2].append(token.split(":", 1)[1])
            continue
        match = _PIN_RE.match(item.split(" --hash")[0].strip())
        if match is None:
            raise LockfileError(f"unsupported lockfile line: {item!r}")
        current = (match.group("name"), match.group("version"), [])
        records.append(current)
        hash_part = item[len(item.split(" --hash")[0]):].strip()
        if hash_part:
            for token in hash_part.split():
                if _HASH_RE.match(token) is None:
                    raise LockfileError(f"malformed hash option: {token!r}")
                current[2].append(token.split(":", 1)[1])

    for name, version, hashes in records:
        key = normalize_name(name)
        if key in pins:
            raise LockfileError(f"duplicate pin for {name}")
        pins[key] = LockedPin(name, version, tuple(hashes))
    return pins


def reconcile(current: dict[str, LockedPin], desired: dict[str, LockedPin]) -> DriftReport:
    """Classify the drift needed to move from ``current`` to ``desired``."""
    entries: list[DriftEntry] = []
    for key in sorted(set(current) | set(desired)):
        old = current.get(key)
        new = desired.get(key)
        if old is None and new is not None:
            entries.append(DriftEntry(new.name, "added", None, new.version, (), new.hashes))
        elif new is None and old is not None:
            entries.append(DriftEntry(old.name, "removed", old.version, None, old.hashes, ()))
        elif old is not None and new is not None:
            entry = _compare_pins(old, new)
            if entry is not None:
                entries.append(entry)
    return DriftReport(tuple(entries))


def _compare_pins(old: LockedPin, new: LockedPin) -> DriftEntry | None:
    old_v = parse_version(old.version)
    new_v = parse_version(new.version)
    if old_v == new_v:
        if old.hashes == new.hashes:
            return None
        kind = "hash_mismatch"
    elif new_v > old_v:
        kind = "upgraded"
    else:
        kind = "downgraded"
    return DriftEntry(new.name, kind, old.version, new.version, old.hashes, new.hashes)


def _sorted_entries(report: DriftReport) -> list[DriftEntry]:
    return sorted(report.entries, key=lambda e: (normalize_name(e.name), e.kind))


def render_json(report: DriftReport) -> str:
    """Render the report as deterministic, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "entries": [
            {
                "name": e.name,
                "kind": e.kind,
                "old_version": e.old_version,
                "new_version": e.new_version,
                "old_hashes": list(e.old_hashes),
                "new_hashes": list(e.new_hashes),
            }
            for e in _sorted_entries(report)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append("| Package | Change | Old | New |")
    lines.append("| --- | --- | --- | --- |")
    for e in _sorted_entries(report):
        old = e.old_version or "-"
        new = e.new_version or "-"
        lines.append(f"| {e.name} | {e.kind} | {old} | {new} |")
    return "\n".join(lines) + "\n"
