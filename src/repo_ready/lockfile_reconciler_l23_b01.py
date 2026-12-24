"""Detect drift between two pinned requirements lockfiles.

:func:`parse_lockfile` reads pip-style lockfile text such as
``requirements.lock``: one ``name==version`` pin per logical line, optionally
with extras, an environment marker and ``--hash=algo:digest`` options, with
``\\`` line continuations and ``#`` comments.  Lines holding only pip options
(``--index-url ...``, ``-r other.txt``) are skipped; anything else that is
not an exact ``==`` pin raises :class:`LockfileError` with its line number.
Package names are PEP 503 normalised and versions parsed as PEP 440, so
``Foo_Bar==1.0`` and ``foo-bar==1.0.0`` are the same pin.

:func:`detect_drift` compares a locked baseline with a current lockfile and
classifies every package that changed:

- ``added``: pinned only in the current lockfile;
- ``removed``: pinned only in the baseline;
- ``upgraded`` / ``downgraded``: the pinned version went up / down;
- ``hash-mismatch``: same version, both sides record hashes, but the hash
  sets differ.

Unchanged pins are omitted.  Entries are sorted by package name, and
:func:`render_markdown` and :func:`render_json` keep that order, so reports
are byte-for-byte reproducible.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

from repo_ready.semver_solver_l23_b01 import Version, VersionError, canonical_name

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)\s*(?:;.*)?$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")
_COMMENT_RE = re.compile(r"(^|\s)#.*$")


class LockfileError(ValueError):
    """Raised for lockfile text that is not a list of exact pins."""


class DriftKind(StrEnum):
    ADDED = "added"
    REMOVED = "removed"
    UPGRADED = "upgraded"
    DOWNGRADED = "downgraded"
    HASH_MISMATCH = "hash-mismatch"


@dataclass(frozen=True)
class LockedPin:
    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    name: str
    kind: DriftKind
    locked: LockedPin | None
    current: LockedPin | None


@dataclass(frozen=True)
class DriftReport:
    entries: tuple[DriftEntry, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        """Number of entries per drift kind, every kind included."""
        return {
            kind.value: sum(entry.kind is kind for entry in self.entries)
            for kind in DriftKind
        }


def _logical_lines(text: str) -> list[tuple[int, str]]:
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
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Return ``canonical name -> LockedPin`` for every pin in ``text``."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if not line or line.startswith("-"):
            continue
        hashes = frozenset(_HASH_RE.findall(line))
        requirement = _HASH_RE.sub("", line).strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin")
        try:
            version = Version.parse(match["version"])
        except VersionError as error:
            raise LockfileError(f"line {number}: {error}") from None
        name = canonical_name(match["name"])
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name}")
        pins[name] = LockedPin(name, version, hashes)
    return pins


def _classify(locked: LockedPin | None, current: LockedPin | None) -> DriftKind | None:
    if locked is None:
        return DriftKind.ADDED
    if current is None:
        return DriftKind.REMOVED
    if current.version > locked.version:
        return DriftKind.UPGRADED
    if current.version < locked.version:
        return DriftKind.DOWNGRADED
    if locked.hashes and current.hashes and locked.hashes != current.hashes:
        return DriftKind.HASH_MISMATCH
    return None


def detect_drift(
    locked: Mapping[str, LockedPin], current: Mapping[str, LockedPin]
) -> DriftReport:
    """Compare a locked baseline with the current pins."""
    entries = []
    for name in sorted(set(locked) | set(current)):
        kind = _classify(locked.get(name), current.get(name))
        if kind is not None:
            entries.append(DriftEntry(name, kind, locked.get(name), current.get(name)))
    return DriftReport(tuple(entries))


def _version_text(pin: LockedPin | None) -> str:
    return str(pin.version) if pin is not None else "-"


def _hash_details(entry: DriftEntry) -> str:
    if entry.kind is not DriftKind.HASH_MISMATCH:
        return ""
    assert entry.locked is not None and entry.current is not None
    expected = ", ".join(sorted(entry.locked.hashes))
    actual = ", ".join(sorted(entry.current.hashes))
    return f"expected {expected}; got {actual}"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table followed by a summary line."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += [
        "| Package | Change | Locked | Current | Details |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in report.entries:
        lines.append(
            f"| {entry.name} | {entry.kind.value} | {_version_text(entry.locked)} "
            f"| {_version_text(entry.current)} | {_hash_details(entry)} |"
        )
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items())
    lines += ["", f"Summary: {summary}"]
    return "\n".join(lines) + "\n"


def _pin_payload(pin: LockedPin | None) -> dict[str, object] | None:
    if pin is None:
        return None
    return {"version": str(pin.version), "hashes": sorted(pin.hashes)}


def render_json(report: DriftReport) -> str:
    """Render ``report`` as indented JSON with sorted keys."""
    payload = {
        "summary": report.counts(),
        "entries": [
            {
                "name": entry.name,
                "change": entry.kind.value,
                "locked": _pin_payload(entry.locked),
                "current": _pin_payload(entry.current),
            }
            for entry in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
