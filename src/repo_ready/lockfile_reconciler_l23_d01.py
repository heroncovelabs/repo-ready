"""Parse hash-pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``pip``-style lockfiles: one ``name==version``
pin per logical line, optional ``--hash=algo:digest`` options (on the same
line or on ``\\``-continued lines), extras, environment markers and comments.
Option lines such as ``--index-url`` are skipped; any requirement that is not
an exact ``==`` pin is rejected.

:func:`detect_drift` compares a locked baseline with the current pins and
classifies every difference as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different hashes).
:func:`render_markdown` and :func:`render_json` produce deterministic reports
sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_d01 import canonicalize_name, parse_version

__all__ = [
    "CHANGE_KINDS",
    "DriftReport",
    "LockfileParseError",
    "Pin",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

ChangeKind = Literal["added", "removed", "upgraded", "downgraded", "hash-mismatch"]
CHANGE_KINDS: tuple[ChangeKind, ...] = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;]+)")
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>[A-Za-z0-9]+:[A-Za-z0-9]+)")


class LockfileParseError(ValueError):
    """Raised for lockfile lines that are not exact pins."""


@dataclass(frozen=True)
class Pin:
    """One locked requirement; ``hashes`` are sorted and de-duplicated."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinChange:
    """A difference for one package; versions are ``None`` on the absent side."""

    name: str
    kind: ChangeKind
    locked_version: str | None
    current_version: str | None
    locked_hashes: tuple[str, ...] = ()
    current_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """All pin changes, sorted by normalised package name."""

    changes: tuple[PinChange, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Return the pins in ``text`` keyed by normalised name, in name order."""
    pins: dict[str, Pin] = {}
    for lineno, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        requirement = re.split(r"\s--", line, maxsplit=1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None or requirement[match.end() :].strip()[:1] not in ("", ";"):
            raise LockfileParseError(f"line {lineno}: expected an exact 'name==version' pin: {line!r}")
        key = canonicalize_name(match.group("name"))
        if key in pins:
            raise LockfileParseError(f"line {lineno}: duplicate pin for {key!r}")
        hashes = tuple(sorted(set(_HASH_RE.findall(line))))
        pins[key] = Pin(key, match.group("version"), hashes)
    return dict(sorted(pins.items()))


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations and drop comments and blank lines."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        content = re.sub(r"(^|\s)#.*", "", raw).rstrip()
        continued = content.endswith("\\")
        buffer.append(content[:-1] if continued else content)
        if not continued:
            joined = " ".join(part.strip() for part in buffer).strip()
            if joined:
                lines.append((start, joined))
            buffer = []
    joined = " ".join(part.strip() for part in buffer).strip()
    if joined:
        lines.append((start, joined))
    return lines


def detect_drift(locked: Mapping[str, Pin], current: Mapping[str, Pin]) -> DriftReport:
    """Classify how ``current`` pins differ from the ``locked`` baseline.

    Versions are compared as PEP 440 versions, so ``1.0`` and ``1.0.0`` are
    the same pin.  A pin whose version is unchanged but whose hash set differs
    is a ``hash-mismatch``.
    """
    old = {canonicalize_name(name): pin for name, pin in locked.items()}
    new = {canonicalize_name(name): pin for name, pin in current.items()}
    changes: list[PinChange] = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before is None:
            assert after is not None
            changes.append(PinChange(name, "added", None, after.version, (), after.hashes))
            continue
        if after is None:
            changes.append(PinChange(name, "removed", before.version, None, before.hashes, ()))
            continue
        old_version, new_version = parse_version(before.version), parse_version(after.version)
        if new_version > old_version:
            kind: ChangeKind = "upgraded"
        elif new_version < old_version:
            kind = "downgraded"
        elif set(before.hashes) != set(after.hashes):
            kind = "hash-mismatch"
        else:
            continue
        changes.append(PinChange(name, kind, before.version, after.version, before.hashes, after.hashes))
    return DriftReport(tuple(changes))


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    summary = ", ".join(f"{count} {kind}" for kind, count in report.counts().items() if count)
    lines += [f"{len(report.changes)} change(s): {summary}.", ""]
    lines += ["| Package | Change | Locked | Current |", "| --- | --- | --- | --- |"]
    for change in report.changes:
        locked = change.locked_version or "-"
        current = change.current_version or "-"
        lines.append(f"| {change.name} | {change.kind} | {locked} | {current} |")
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON."""
    payload = {
        "changes": [
            {
                "current_hashes": list(change.current_hashes),
                "current_version": change.current_version,
                "kind": change.kind,
                "locked_hashes": list(change.locked_hashes),
                "locked_version": change.locked_version,
                "name": change.name,
            }
            for change in report.changes
        ],
        "has_drift": report.has_drift,
        "summary": report.counts(),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
