"""Parse pip requirements lockfiles and report drift between two snapshots.

A lockfile line has the form ``name==version [--hash=sha256:<hex> ...]``.
Blank lines and ``#`` comments are ignored, and a trailing backslash joins a
line with the next one.  Names are normalised per PEP 503 (lower case, runs of
``-``, ``_`` and ``.`` collapsed to ``-``).

:func:`detect_drift` compares a baseline lock with a current lock and
classifies every package name as:

* ``added``: pinned only in the current lock;
* ``removed``: pinned only in the baseline;
* ``upgraded`` / ``downgraded``: pinned in both with a different version
  (ordering uses :mod:`semver_solver_l23_b01`);
* ``hash_mismatch``: same version in both, but the set of hashes differs;
* unchanged packages are not reported.

Reports render as Markdown or JSON with entries sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from repo_ready.semver_solver_l23_b01 import compare_versions, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockEntry",
    "detect_drift",
    "normalize_name",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

Kind = Literal["added", "removed", "upgraded", "downgraded", "hash_mismatch"]

_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[^\s;]+)(?P<rest>.*)$"
)
_HASH_RE = re.compile(r"--hash=sha256:([0-9a-fA-F]{64})(?=\s|$)")
_SEPARATORS = re.compile(r"[-_.]+")


@dataclass(frozen=True)
class LockEntry:
    """A single pinned package from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class DriftEntry:
    """A classified difference for one package.

    ``before`` and ``after`` are the pinned versions (``None`` when absent).
    """

    name: str
    kind: Kind
    before: str | None
    after: str | None


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name."""

    entries: tuple[DriftEntry, ...]

    @property
    def clean(self) -> bool:
        return not self.entries

    def by_kind(self, kind: Kind) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a package name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return _SEPARATORS.sub("-", name.strip()).lower()


def parse_lockfile(text: str) -> dict[str, LockEntry]:
    """Parse lockfile text into entries keyed by normalised name.

    Raises ``ValueError`` for non-string input, a line that is not a
    ``name==version`` pin, malformed hash options, or a package pinned twice.
    """
    if not isinstance(text, str):
        raise ValueError("lockfile text must be a string")
    entries: dict[str, LockEntry] = {}
    logical: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        stripped = raw.strip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        logical.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        logical.append((start, buffer.strip()))
    for number, line in logical:
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: not a name==version pin: {line!r}")
        try:
            parse_version(match.group("version"))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        rest = match.group("rest").strip()
        hashes = _HASH_RE.findall(rest)
        leftover = _HASH_RE.sub("", rest).strip()
        if leftover:
            raise ValueError(f"line {number}: unsupported option {leftover!r}")
        if rest and not hashes:
            raise ValueError(f"line {number}: malformed --hash option in {rest!r}")
        name = normalize_name(match.group("name"))
        if name in entries:
            raise ValueError(f"line {number}: {name} is pinned more than once")
        entries[name] = LockEntry(
            name=name,
            version=match.group("version"),
            hashes=frozenset(h.lower() for h in hashes),
        )
    return entries


def _classify(name: str, old: LockEntry | None, new: LockEntry | None) -> DriftEntry | None:
    if old is None and new is not None:
        return DriftEntry(name, "added", None, new.version)
    if new is None and old is not None:
        return DriftEntry(name, "removed", old.version, None)
    assert old is not None and new is not None
    order = compare_versions(new.version, old.version)
    if order > 0:
        return DriftEntry(name, "upgraded", old.version, new.version)
    if order < 0:
        return DriftEntry(name, "downgraded", old.version, new.version)
    if old.hashes != new.hashes:
        return DriftEntry(name, "hash_mismatch", old.version, new.version)
    return None


def detect_drift(
    baseline: Mapping[str, LockEntry] | str,
    current: Mapping[str, LockEntry] | str,
) -> DriftReport:
    """Compare two lockfiles (text or already-parsed entries)."""
    old = parse_lockfile(baseline) if isinstance(baseline, str) else dict(baseline)
    new = parse_lockfile(current) if isinstance(current, str) else dict(current)
    entries: list[DriftEntry] = []
    for name in sorted(set(old) | set(new)):
        drift = _classify(name, old.get(name), new.get(name))
        if drift is not None:
            entries.append(drift)
    return DriftReport(entries=tuple(entries))


def render_json(report: DriftReport) -> str:
    """Render the report as deterministic, indented JSON."""
    payload = {
        "clean": report.clean,
        "entries": [
            {"name": e.name, "kind": e.kind, "before": e.before, "after": e.after}
            for e in report.entries
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if report.clean:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines.append("| Package | Change | Before | After |")
    lines.append("| --- | --- | --- | --- |")
    for e in report.entries:
        before = e.before if e.before is not None else "-"
        after = e.after if e.after is not None else "-"
        lines.append(f"| {e.name} | {e.kind} | {before} | {after} |")
    return "\n".join(lines) + "\n"
