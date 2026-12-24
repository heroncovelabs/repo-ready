"""Parse pinned requirements lockfiles and report drift between two of them.

A lockfile is a ``requirements.txt`` style file where every requirement is an
exact ``name==version`` pin, optionally followed by ``--hash=algo:digest``
options (possibly on ``\\``-continued lines)::

    requests==2.31.0 \\
        --hash=sha256:aaaa...

Comments, blank lines and global options such as ``--index-url`` are
ignored; extras and environment markers are stripped from the pin.  Names are
normalised per PEP 503 and versions are compared with PEP 440 semantics.

:func:`detect_drift` compares a *baseline* lockfile with a *current* one and
classifies each differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different hash set).
:func:`render_markdown` and :func:`render_json` produce deterministic reports
sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, normalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "PinChange",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*==\s*(?P<version>\S+)")
_OPTIONS_RE = re.compile(r"\s--")
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<hash>\w+:[0-9A-Fa-f]+)")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


class LockfileError(ValueError):
    """Raised when a lockfile line is not an exact pin."""


@dataclass(frozen=True)
class LockedPin:
    """A single ``name==version`` pin with its allowed artifact hashes."""

    name: str
    version: str
    hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinChange:
    """One drifted package between the baseline and current lockfiles."""

    name: str
    kind: str
    baseline: LockedPin | None
    current: LockedPin | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "baseline_version": self.baseline.version if self.baseline else None,
            "current_version": self.current.version if self.current else None,
            "baseline_hashes": list(self.baseline.hashes) if self.baseline else [],
            "current_hashes": list(self.current.hashes) if self.current else [],
        }


@dataclass(frozen=True)
class DriftReport:
    """All pin changes, sorted by package name."""

    changes: tuple[PinChange, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def summary(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\``-continued lines, dropping comments; yield (first line number, content)."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines() + [""], start=1):
        content = _COMMENT_RE.sub("", raw).strip()
        if not buffer:
            start = number
        continued = content.endswith("\\")
        buffer.append(content.removesuffix("\\").strip())
        if continued:
            continue
        joined = " ".join(part for part in buffer if part)
        buffer = []
        if joined:
            lines.append((start, joined))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile text into pins keyed by normalised package name.

    Raises :class:`LockfileError` for non-exact requirements, invalid versions
    and duplicate packages.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # global option such as --index-url or -r
        requirement = _OPTIONS_RE.split(line, maxsplit=1)[0]
        match = _PIN_RE.fullmatch(requirement.split(";", 1)[0].strip())
        if match is None:
            raise LockfileError(f"line {number}: expected an exact 'name==version' pin, got {line!r}")
        name = normalize_name(match["name"])
        version = match["version"]
        try:
            Version.parse(version)
        except InvalidVersion as exc:
            raise LockfileError(f"line {number}: {exc}") from exc
        if name in pins:
            raise LockfileError(f"line {number}: duplicate pin for {name!r}")
        hashes = tuple(sorted({h["hash"].lower() for h in _HASH_RE.finditer(line)}))
        pins[name] = LockedPin(name, version, hashes)
    return dict(sorted(pins.items()))


def _classify(baseline: LockedPin | None, current: LockedPin | None) -> str | None:
    if baseline is None:
        return "added"
    if current is None:
        return "removed"
    old, new = Version.parse(baseline.version), Version.parse(current.version)
    if new > old:
        return "upgraded"
    if new < old:
        return "downgraded"
    if baseline.hashes != current.hashes:
        return "hash-mismatch"
    return None


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Compare two parsed lockfiles and classify every drifted pin."""
    changes = []
    for name in sorted(set(baseline) | set(current)):
        old, new = baseline.get(name), current.get(name)
        kind = _classify(old, new)
        if kind is not None:
            changes.append(PinChange(name, kind, old, new))
    return DriftReport(tuple(changes))


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += ["| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for change in sorted(report.changes, key=lambda c: c.name):
        old = change.baseline.version if change.baseline else "-"
        new = change.current.version if change.current else "-"
        lines.append(f"| {change.name} | {change.kind} | {old} | {new} |")
    counts = ", ".join(f"{count} {kind}" for kind, count in report.summary().items())
    lines += ["", f"Summary: {counts}"]
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render the report as stable, indented JSON sorted by package name."""
    payload = {
        "has_drift": report.has_drift,
        "summary": report.summary(),
        "changes": [change.to_dict() for change in sorted(report.changes, key=lambda c: c.name)],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
