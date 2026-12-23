"""Parse hash-pinned requirements lockfiles and report drift against new pins.

Lockfile lines have the form ``name==version [--hash=sha256:...]...``.  Comment
lines start with ``#``, blank lines are skipped and a trailing backslash joins
a line with the next one.  Names are normalised per PEP 503.

:func:`detect_drift` compares the locked pins with a set of current pins and
classifies every package as one of:

* ``added`` - pinned now but absent from the lockfile;
* ``removed`` - in the lockfile but no longer pinned;
* ``upgraded`` / ``downgraded`` - the version moved up or down;
* ``hash_mismatch`` - same version, but the set of hashes differs.

Reports render to Markdown or JSON; entries are always sorted by name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_b01 import (
    InvalidVersionError,
    Version,
    normalize_name,
    parse_version,
)

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockPin",
    "LockfileError",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

_HASH_RE = re.compile(r"^--hash=sha256:[0-9a-f]{64}$")
_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;]+)$")
_CATEGORIES = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")


class LockfileError(ValueError):
    """Raised for malformed lockfile lines, duplicate pins or invalid input."""


@dataclass(frozen=True)
class LockPin:
    """A pinned package: normalised name, version text and sorted sha256 hashes."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()

    @property
    def parsed_version(self) -> Version:
        return parse_version(self.version)


@dataclass(frozen=True)
class DriftEntry:
    """One drifted package with its old and new state (``None`` when absent)."""

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...] = field(default=())

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        if kind not in _CATEGORIES:
            raise LockfileError(f"unknown drift kind: {kind!r}")
        return tuple(e for e in self.entries if e.kind == kind)

    @property
    def is_clean(self) -> bool:
        return not self.entries


def _parse_line(line: str, lineno: int) -> LockPin:
    tokens = line.split()
    if not tokens:
        raise LockfileError(f"line {lineno}: empty requirement line")
    match = _PIN_RE.match(tokens[0])
    if match is None:
        raise LockfileError(f"line {lineno}: expected 'name==version', got {tokens[0]!r}")
    try:
        parse_version(match["version"])
    except InvalidVersionError as exc:
        raise LockfileError(f"line {lineno}: {exc}") from exc
    hashes = []
    for token in tokens[1:]:
        if not _HASH_RE.match(token):
            raise LockfileError(f"line {lineno}: malformed hash option {token!r}")
        hashes.append(token[len("--hash=sha256:"):])
    return LockPin(
        name=normalize_name(match["name"]),
        version=match["version"],
        hashes=tuple(sorted(set(hashes))),
    )


def parse_lockfile(text: str) -> dict[str, LockPin]:
    """Parse lockfile ``text`` into a mapping of normalised name to :class:`LockPin`.

    Raises :class:`LockfileError` on a non-string input, a malformed line, an
    invalid version, or a package pinned twice.
    """
    if not isinstance(text, str):
        raise LockfileError(f"lockfile text must be a string, got {type(text).__name__}")
    pins: dict[str, LockPin] = {}
    logical: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if not buffer:
            start = lineno
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        logical.append((start, buffer))
        buffer = ""
    if buffer:
        logical.append((start, buffer))
    for lineno, content in logical:
        pin = _parse_line(content, lineno)
        if pin.name in pins:
            raise LockfileError(f"line {lineno}: duplicate pin for {pin.name!r}")
        pins[pin.name] = pin
    return dict(sorted(pins.items()))


def _classify(name: str, old: LockPin | None, new: LockPin | None) -> DriftEntry | None:
    if old is None:
        return DriftEntry(name, "added", None, new.version, (), new.hashes)
    if new is None:
        return DriftEntry(name, "removed", old.version, None, old.hashes, ())
    old_v, new_v = old.parsed_version, new.parsed_version
    if new_v > old_v:
        kind = "upgraded"
    elif new_v < old_v:
        kind = "downgraded"
    elif old.hashes != new.hashes:
        kind = "hash_mismatch"
    else:
        return None
    return DriftEntry(name, kind, old.version, new.version, old.hashes, new.hashes)


def detect_drift(
    locked: Mapping[str, LockPin],
    current: Mapping[str, LockPin],
) -> DriftReport:
    """Compare ``locked`` pins with ``current`` pins and classify the differences.

    Both mappings go from normalised name to :class:`LockPin`.  Packages that
    match exactly (same version and hashes) are not reported.
    """
    for label, pins in (("locked", locked), ("current", current)):
        if not isinstance(pins, Mapping):
            raise LockfileError(f"{label} pins must be a mapping")
    entries = []
    for name in sorted(set(locked) | set(current)):
        entry = _classify(name, locked.get(name), current.get(name))
        if entry is not None:
            entries.append(entry)
    return DriftReport(tuple(entries))


def _hash_text(hashes: tuple[str, ...]) -> str:
    return ", ".join(hashes) if hashes else "-"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown document with one table row per entry."""
    if not isinstance(report, DriftReport):
        raise LockfileError("render_markdown expects a DriftReport")
    lines = ["# Lockfile drift report", ""]
    if report.is_clean:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append("| Package | Change | Locked | Current | Hashes (locked -> current) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for e in report.entries:
        lines.append(
            f"| {e.name} | {e.kind} | {e.old_version or '-'} | {e.new_version or '-'} "
            f"| {_hash_text(e.old_hashes)} -> {_hash_text(e.new_hashes)} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as deterministic JSON (sorted keys, entries sorted by name)."""
    if not isinstance(report, DriftReport):
        raise LockfileError("render_json expects a DriftReport")
    payload = {
        "clean": report.is_clean,
        "entries": [
            {
                "name": e.name,
                "kind": e.kind,
                "old_version": e.old_version,
                "new_version": e.new_version,
                "old_hashes": list(e.old_hashes),
                "new_hashes": list(e.new_hashes),
            }
            for e in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
