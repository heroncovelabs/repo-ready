"""Parse pip ``requirements`` lockfiles and reconcile drift between two of them.

A lockfile is the hash-pinned format produced by ``pip-compile
--generate-hashes`` or ``uv pip compile``::

    requests==2.31.0 \\
        --hash=sha256:aaaa... \\
        --hash=sha256:bbbb...
    idna==3.6 ; python_version >= "3.8" --hash=sha256:cccc...

:func:`parse_lockfile` turns such text into :class:`LockedPin` objects keyed
by PEP 503 normalised name.  :func:`detect_drift` compares a *baseline*
lock with a *current* one and classifies every package as ``added``,
``removed``, ``upgraded``, ``downgraded``, ``hash-mismatch`` or
``unchanged``.  :func:`render_markdown` and :func:`render_json` produce
deterministic reports with entries sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, normalize_name

__all__ = [
    "ADDED",
    "DOWNGRADED",
    "DriftEntry",
    "DriftReport",
    "HASH_MISMATCH",
    "LockParseError",
    "LockedPin",
    "REMOVED",
    "UNCHANGED",
    "UPGRADED",
    "detect_drift",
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

KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH, UNCHANGED)


class LockParseError(ValueError):
    """Raised for lockfile lines that are not exact ``name==version`` pins."""

    def __init__(self, line_no: int, line: str, reason: str) -> None:
        self.line_no = line_no
        self.line = line
        super().__init__(f"line {line_no}: {reason}: {line.strip()!r}")


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = field(default_factory=frozenset)
    marker: str | None = None
    line_no: int = 0


_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>[^\s;\\]+)\s*(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[A-Fa-f0-9]+)")


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.rstrip()
        if not buffer:
            start = number
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(stripped)
        lines.append((start, " ".join(part.strip() for part in buffer)))
        buffer = []
    if buffer:
        lines.append((start, " ".join(part.strip() for part in buffer)))
    return lines


def parse_lockfile(text: str, *, strict: bool = True) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by normalised name.

    Blank lines, comments and option lines (``--index-url`` …) are skipped.
    With ``strict`` (default), non-exact requirements and duplicate names
    raise :class:`LockParseError`; otherwise they are ignored.
    """
    pins: dict[str, LockedPin] = {}
    for line_no, line in _logical_lines(text):
        content = re.sub(r"(^|\s)#.*$", "", line).strip()
        if not content or content.startswith("-"):
            continue
        match = _PIN_RE.match(content)
        if not match:
            if strict:
                raise LockParseError(line_no, line, "not an exact pin")
            continue
        name = normalize_name(match.group("name"))
        version = match.group("version")
        rest = match.group("rest")
        hashes = frozenset(
            f"{m.group('algo').lower()}:{m.group('digest').lower()}" for m in _HASH_RE.finditer(rest)
        )
        marker_text = _HASH_RE.sub("", rest).strip()
        marker = marker_text[1:].strip() if marker_text.startswith(";") else None
        if marker_text and marker is None and strict:
            raise LockParseError(line_no, line, "unexpected trailing content")
        if name in pins:
            if strict:
                raise LockParseError(line_no, line, f"duplicate pin for {name!r}")
            continue
        pins[name] = LockedPin(name, version, hashes, marker or None, line_no)
    return dict(sorted(pins.items()))


@dataclass(frozen=True)
class DriftEntry:
    """How one package differs between the baseline and current lock."""

    name: str
    kind: str
    old_version: str | None
    new_version: str | None
    added_hashes: tuple[str, ...] = ()
    removed_hashes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "added_hashes": list(self.added_hashes),
            "removed_hashes": list(self.removed_hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...]

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(e for e in self.entries if e.kind == kind)

    @property
    def added(self) -> tuple[DriftEntry, ...]:
        return self.by_kind(ADDED)

    @property
    def removed(self) -> tuple[DriftEntry, ...]:
        return self.by_kind(REMOVED)

    @property
    def upgraded(self) -> tuple[DriftEntry, ...]:
        return self.by_kind(UPGRADED)

    @property
    def downgraded(self) -> tuple[DriftEntry, ...]:
        return self.by_kind(DOWNGRADED)

    @property
    def hash_mismatched(self) -> tuple[DriftEntry, ...]:
        return self.by_kind(HASH_MISMATCH)

    @property
    def has_drift(self) -> bool:
        return any(e.kind != UNCHANGED for e in self.entries)

    def summary(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in KINDS}


def _compare_versions(old: str, new: str) -> int:
    try:
        a, b = Version(old), Version(new)
    except InvalidVersion:
        return (old > new) - (old < new)
    return (a > b) - (a < b)


def detect_drift(
    baseline: Mapping[str, LockedPin],
    current: Mapping[str, LockedPin],
    *,
    include_unchanged: bool = False,
) -> DriftReport:
    """Classify the difference between two parsed lockfiles."""
    old = {normalize_name(k): v for k, v in baseline.items()}
    new = {normalize_name(k): v for k, v in current.items()}
    entries: list[DriftEntry] = []
    for name in sorted(set(old) | set(new)):
        before, after = old.get(name), new.get(name)
        if before is None:
            assert after is not None
            entries.append(DriftEntry(name, ADDED, None, after.version, tuple(sorted(after.hashes))))
            continue
        if after is None:
            entries.append(DriftEntry(name, REMOVED, before.version, None, (), tuple(sorted(before.hashes))))
            continue
        added = tuple(sorted(after.hashes - before.hashes))
        removed = tuple(sorted(before.hashes - after.hashes))
        order = _compare_versions(before.version, after.version)
        if order < 0:
            kind = UPGRADED
        elif order > 0:
            kind = DOWNGRADED
        elif after.hashes != before.hashes:
            kind = HASH_MISMATCH
        else:
            kind = UNCHANGED
        if kind == UNCHANGED and not include_unchanged:
            continue
        entries.append(DriftEntry(name, kind, before.version, after.version, added, removed))
    return DriftReport(tuple(entries))


def reconcile(baseline_text: str, current_text: str, *, include_unchanged: bool = False) -> DriftReport:
    """Parse two lockfile texts and return their :class:`DriftReport`."""
    return detect_drift(parse_lockfile(baseline_text), parse_lockfile(current_text), include_unchanged=include_unchanged)


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, sorted, indented JSON."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "entries": [e.to_dict() for e in sorted(report.entries, key=lambda e: e.name)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    return "—" if value is None else f"`{value}`"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.entries or not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = report.summary()
    lines.append(", ".join(f"{kind}: {summary[kind]}" for kind in KINDS if summary[kind]))
    lines += ["", "| Package | Change | Baseline | Current | Hashes |", "| --- | --- | --- | --- | --- |"]
    for entry in sorted(report.entries, key=lambda e: e.name):
        hashes = []
        if entry.added_hashes:
            hashes.append(f"+{len(entry.added_hashes)}")
        if entry.removed_hashes:
            hashes.append(f"-{len(entry.removed_hashes)}")
        lines.append(
            f"| {entry.name} | {entry.kind} | {_cell(entry.old_version)} | {_cell(entry.new_version)} | "
            f"{' '.join(hashes) or '—'} |"
        )
    return "\n".join(lines) + "\n"
