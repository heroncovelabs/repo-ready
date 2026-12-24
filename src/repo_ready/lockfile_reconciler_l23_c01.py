"""Parse pinned requirements lockfiles and reconcile drift between two of them.

:func:`parse_lockfile` reads a pip ``requirements.lock`` style document::

    requests==2.31.0 \\
        --hash=sha256:aaaa... \\
        --hash=sha256:bbbb...
    idna==3.6 ; python_version >= "3.8"

Comments, blank lines and option lines (``-r``, ``--index-url`` ...) are
skipped; backslash continuations are joined; extras and environment markers
are tolerated; names are normalised per PEP 503.  Every requirement line must
be an exact ``==`` (or ``===``) pin, otherwise :class:`LockfileError` names the
offending line.

:func:`detect_drift` compares a *baseline* lock with a *current* one and
classifies each package as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different hash set).
Versions are compared with PEP 440 semantics, so ``1.0`` and ``1.0.0`` are the
same pin.  :func:`render_markdown` and :func:`render_json` emit byte-stable
reports with entries sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, normalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftEntry",
    "DriftKind",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "detect_drift",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

DriftKind = Literal["added", "removed", "upgraded", "downgraded", "hash-mismatch"]
DRIFT_KINDS: tuple[DriftKind, ...] = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*"
    r"(?P<op>===|==)\s*(?P<version>[^\s;]+)\s*(?:;(?P<marker>.*))?$"
)
_OPTIONS_SPLIT_RE = re.compile(r"\s(?=--)")
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9_]+):(?P<digest>[A-Za-z0-9]+)")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact pin."""

    def __init__(self, line_no: int, line: str, reason: str) -> None:
        self.line_no = line_no
        self.line = line
        super().__init__(f"line {line_no}: {reason}: {line!r}")


@dataclass(frozen=True)
class LockedPin:
    """One exact pin: normalised name, version string and ``algo:digest`` hashes."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()
    marker: str | None = None


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.split(" #", 1)[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not buffer:
            start = number
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1].strip())
            continue
        buffer.append(stripped.strip())
        joined = " ".join(part for part in buffer if part)
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer:
        joined = " ".join(part for part in buffer if part)
        if joined:
            lines.append((start, joined))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by normalised name, sorted."""
    pins: dict[str, LockedPin] = {}
    for line_no, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement, *rest = _OPTIONS_SPLIT_RE.split(line, maxsplit=1)
        options = rest[0] if rest else ""
        match = _PIN_RE.match(requirement.strip())
        if match is None:
            raise LockfileError(line_no, line, "expected an exact '==' pin")
        name = normalize_name(match.group("name"))
        version = match.group("version")
        if match.group("op") == "==":
            try:
                Version(version)
            except InvalidVersion as exc:
                raise LockfileError(line_no, line, "invalid version") from exc
        hashes = frozenset(
            f"{m.group('algo').lower()}:{m.group('digest').lower()}"
            for m in _HASH_RE.finditer(options)
        )
        if name in pins:
            raise LockfileError(line_no, line, f"duplicate pin for {name}")
        marker = (match.group("marker") or "").strip() or None
        pins[name] = LockedPin(name, version, hashes, marker)
    return dict(sorted(pins.items()))


@dataclass(frozen=True)
class DriftEntry:
    """A single drifted package."""

    name: str
    kind: DriftKind
    old_version: str | None
    new_version: str | None
    removed_hashes: tuple[str, ...] = ()
    added_hashes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "removed_hashes": list(self.removed_hashes),
            "added_hashes": list(self.added_hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    """All drift between two lockfiles, entries sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_kind(self, kind: DriftKind) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)

    def counts(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in DRIFT_KINDS}

    def as_dict(self) -> dict[str, object]:
        return {
            "has_drift": self.has_drift,
            "counts": self.counts(),
            "entries": [entry.as_dict() for entry in self.entries],
            "unchanged": list(self.unchanged),
        }


def _coerce(lock: Mapping[str, LockedPin] | str) -> dict[str, LockedPin]:
    if isinstance(lock, str):
        return parse_lockfile(lock)
    return {normalize_name(name): pin for name, pin in lock.items()}


def _compare(old: str, new: str) -> int:
    try:
        a, b = Version(old), Version(new)
    except InvalidVersion:
        # Arbitrary (===) pins: only exact string equality counts as unchanged.
        return 0 if old == new else (-1 if old < new else 1)
    return (a > b) - (a < b)


def detect_drift(
    baseline: Mapping[str, LockedPin] | str,
    current: Mapping[str, LockedPin] | str,
) -> DriftReport:
    """Classify every difference between ``baseline`` and ``current``.

    Either argument may be lockfile text or the result of
    :func:`parse_lockfile`.  A version change takes precedence over a hash
    change; a hash mismatch is only reported when the versions are equal.
    """
    old, new = _coerce(baseline), _coerce(current)
    entries: list[DriftEntry] = []
    unchanged: list[str] = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before is None:
            assert after is not None
            entries.append(DriftEntry(name, "added", None, after.version, (), tuple(sorted(after.hashes))))
            continue
        if after is None:
            entries.append(DriftEntry(name, "removed", before.version, None, tuple(sorted(before.hashes)), ()))
            continue
        removed = tuple(sorted(before.hashes - after.hashes))
        added = tuple(sorted(after.hashes - before.hashes))
        order = _compare(before.version, after.version)
        if order < 0:
            entries.append(DriftEntry(name, "upgraded", before.version, after.version, removed, added))
        elif order > 0:
            entries.append(DriftEntry(name, "downgraded", before.version, after.version, removed, added))
        elif removed or added:
            entries.append(DriftEntry(name, "hash-mismatch", before.version, after.version, removed, added))
        else:
            unchanged.append(name)
    return DriftReport(tuple(entries), tuple(unchanged))


def reconcile(baseline_text: str, current_text: str) -> DriftReport:
    """Parse two lockfile documents and return their drift report."""
    return detect_drift(parse_lockfile(baseline_text), parse_lockfile(current_text))


def render_json(report: DriftReport) -> str:
    """Render ``report`` as canonical JSON (sorted keys, two-space indent)."""
    return json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    return "-" if value is None else value.replace("|", "\\|")


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table sorted by name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append(f"No drift detected ({len(report.unchanged)} unchanged).")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    summary = ", ".join(f"{counts[kind]} {kind}" for kind in DRIFT_KINDS if counts[kind])
    lines.append(f"{len(report.entries)} drifted, {len(report.unchanged)} unchanged: {summary}.")
    lines.extend(["", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"])
    for entry in report.entries:
        lines.append(
            f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.old_version)} | {_cell(entry.new_version)} |"
        )
    mismatches = report.by_kind("hash-mismatch")
    if mismatches:
        lines.extend(["", "## Hash mismatches", ""])
        for entry in mismatches:
            lines.append(f"- **{entry.name}** {entry.new_version}")
            lines.extend(f"  - removed `{digest}`" for digest in entry.removed_hashes)
            lines.extend(f"  - added `{digest}`" for digest in entry.added_hashes)
    return "\n".join(lines) + "\n"
