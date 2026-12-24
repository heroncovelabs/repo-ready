"""Reconcile two pinned requirements lockfiles and report their drift.

A lockfile holds exact ``name==version`` pins with optional
``--hash=algorithm:digest`` options, backslash continuations, comments, extras
and environment markers.  Names are normalised per PEP 503; extras and markers
do not take part in the comparison.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from repo_ready.semver_solver_l23_a01 import InvalidVersion, Version, normalize_name

__all__ = [
    "DriftEntry",
    "LockDriftReport",
    "LockfileError",
    "Pin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatched")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*")
_HASH_RE = re.compile(r"--hash(?:=|\s+)(?P<algorithm>[A-Za-z0-9_]+):(?P<digest>[0-9A-Fa-f]+)(?=\s|$)")
_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9._-]+)\s*(?:\[[^\]]*\])?\s*==(?!=)\s*(?P<version>[^\s;]+)\s*(?:;.*)?"
)
# Options that would pull pins from elsewhere; other options do not affect pins.
_UNSUPPORTED_OPTIONS = ("-r", "-c", "-e", "--requirement", "--constraint", "--editable")


class LockfileError(ValueError):
    """A lockfile line cannot be read as an exact pin."""


@dataclass(frozen=True)
class Pin:
    """One locked package; ``hashes`` is sorted and free of duplicates."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftEntry:
    """A package that differs between two lockfiles.

    ``kind`` is ``added``, ``removed``, ``upgraded``, ``downgraded`` or
    ``hash-mismatched``.  The side on which a package is absent has a ``None``
    version and no hashes.
    """

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class LockDriftReport:
    """Drift entries sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into pins keyed by normalised name.

    Raises :class:`LockfileError` for a line that is not an exact pin, has a
    malformed version or hash, includes other files or repeats a package.
    """
    pins: dict[str, Pin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            if line.startswith(_UNSUPPORTED_OPTIONS):
                raise LockfileError(f"line {number}: unsupported option: {line!r}")
            continue
        hashes = {
            f"{match['algorithm'].lower()}:{match['digest'].lower()}"
            for match in _HASH_RE.finditer(line)
        }
        match = _PIN_RE.fullmatch(_HASH_RE.sub("", line).strip())
        # A leftover option means a hash (or another option) was not understood.
        if match is None or " --" in match[0]:
            raise LockfileError(f"line {number}: not an exact pin: {line!r}")
        try:
            name = normalize_name(match["name"])
            Version.parse(match["version"])
        except (InvalidVersion, ValueError) as error:
            raise LockfileError(f"line {number}: {error}") from error
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        pins[name] = Pin(name, match["version"], tuple(sorted(hashes)))
    return pins


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Strip comments and join continuations, keeping each first line number."""
    lines: list[tuple[int, str]] = []
    parts: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT_RE.sub("", raw).strip()
        start = start if parts else number
        continued = line.endswith("\\")
        parts.append(line.removesuffix("\\").strip())
        if continued:
            continue
        joined = " ".join(part for part in parts if part)
        parts = []
        if joined:
            lines.append((start, joined))
    joined = " ".join(part for part in parts if part)
    if joined:
        lines.append((start, joined))
    return lines


def detect_drift(old: Mapping[str, Pin], new: Mapping[str, Pin]) -> LockDriftReport:
    """Classify how the ``new`` pins differ from the ``old`` ones.

    Both mappings are keyed by normalised name, as returned by
    :func:`parse_lockfile`.  A version change is an upgrade or downgrade by
    PEP 440 order.  Equal versions whose hash sets differ, including hashes
    present on one side only, are hash-mismatched.
    """
    entries: list[DriftEntry] = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before is None:
            kind = "added"
        elif after is None:
            kind = "removed"
        else:
            old_version = Version.parse(before.version)
            new_version = Version.parse(after.version)
            if new_version > old_version:
                kind = "upgraded"
            elif new_version < old_version:
                kind = "downgraded"
            elif set(before.hashes) != set(after.hashes):
                kind = "hash-mismatched"
            else:
                continue
        entries.append(
            DriftEntry(
                name=name,
                kind=kind,
                old_version=before.version if before else None,
                new_version=after.version if after else None,
                old_hashes=before.hashes if before else (),
                new_hashes=after.hashes if after else (),
            )
        )
    return LockDriftReport(tuple(entries))


def _sorted_entries(report: LockDriftReport) -> list[DriftEntry]:
    return sorted(report.entries, key=lambda entry: entry.name)


def render_json(report: LockDriftReport) -> str:
    """Render ``report`` as indented JSON with sorted keys and a final newline."""
    entries = _sorted_entries(report)
    payload = {
        "has_drift": report.has_drift,
        "summary": {kind: sum(e.kind == kind for e in entries) for kind in _KINDS},
        "entries": [asdict(entry) for entry in entries],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: LockDriftReport) -> str:
    """Render ``report`` as a Markdown table with a final newline."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
    else:
        lines.append("| Package | Change | Old version | New version | Old hashes | New hashes |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in _sorted_entries(report):
            cells = (
                entry.name,
                entry.kind,
                entry.old_version or "-",
                entry.new_version or "-",
                "<br>".join(entry.old_hashes) or "-",
                "<br>".join(entry.new_hashes) or "-",
            )
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
