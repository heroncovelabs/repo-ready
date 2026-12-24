"""Requirements lockfile parsing and drift detection between two lockfiles.

``parse_lockfile`` reads pip-style ``requirements.lock`` text: one exact pin
(``name==version`` or ``name===version``, optionally with extras and an
environment marker) per logical line, backslash continuations, ``#`` comments
and any number of ``--hash=algo:digest`` options.  Other option lines (``-r``,
``--index-url`` and the like) are skipped.  Names are PEP 503 normalised and
versions parsed as PEP 440, so ``Foo_Bar==1.0`` and ``foo-bar==1.0.0`` denote
the same pin.

``detect_drift`` compares a committed lockfile against a freshly resolved one
and classifies every differing package as ``added``, ``removed``,
``upgraded``, ``downgraded`` or ``hash_mismatch`` (same version, different
hash set).  ``render_markdown`` and ``render_json`` produce reports sorted by
package name whose text depends only on the two inputs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_d01 import Version, canonicalize_name

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_HASH_OPTION_RE = re.compile(r"--hash(?:=|\s+)(\S+)")
_HASH_VALUE_RE = re.compile(r"^[a-z0-9]+:[0-9a-f]+$")
_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*(?P<version>\S+)$"
)


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile."""

    name: str
    version: Version
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """A package whose pin differs between the locked and resolved lockfiles."""

    name: str
    kind: str
    locked_version: str | None
    resolved_version: str | None
    locked_hashes: tuple[str, ...] = ()
    resolved_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """Drift entries sorted by package name plus the number of unchanged pins."""

    entries: tuple[DriftEntry, ...]
    unchanged: int

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def counts(self) -> dict[str, int]:
        """Return the number of entries per drift kind, in ``DRIFT_KINDS`` order."""
        return {kind: sum(entry.kind == kind for entry in self.entries) for kind in DRIFT_KINDS}


def _logical_lines(text: str):
    """Yield ``(first physical line number, joined line)`` with comments removed."""
    buffer: list[str] = []
    start = 1
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        line = _COMMENT_RE.sub("", raw).rstrip()
        if line.endswith("\\"):
            buffer.append(line[:-1])
            continue
        buffer.append(line)
        joined = " ".join(buffer).strip()
        buffer = []
        if joined:
            yield start, joined
    joined = " ".join(buffer).strip()
    if joined:
        yield start, joined


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by canonical name, sorted by name.

    Raises ``ValueError`` naming the line for anything that is not an exact
    pin, an invalid version or hash, or a package pinned twice.
    """
    pins: dict[str, LockedPin] = {}
    for line_no, line in _logical_lines(text):
        if line.startswith("-"):
            continue
        hashes = frozenset(value.lower() for value in _HASH_OPTION_RE.findall(line))
        requirement = _HASH_OPTION_RE.sub(" ", line).split(";", 1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise ValueError(f"line {line_no}: expected an exact 'name==version' pin")
        try:
            version = Version.parse(match["version"])
        except ValueError as exc:
            raise ValueError(f"line {line_no}: {exc}") from None
        invalid = sorted(value for value in hashes if not _HASH_VALUE_RE.match(value))
        if invalid:
            raise ValueError(f"line {line_no}: invalid hash {invalid[0]!r}")
        name = canonicalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {line_no}: duplicate pin for {name!r}")
        pins[name] = LockedPin(name, version, hashes)
    return dict(sorted(pins.items()))


def detect_drift(locked: Mapping[str, LockedPin], resolved: Mapping[str, LockedPin]) -> DriftReport:
    """Classify how ``resolved`` pins differ from the ``locked`` ones.

    Both mappings are keyed by canonical name, as returned by ``parse_lockfile``.
    Equal versions with different hash sets are reported as ``hash_mismatch``.
    """
    entries: list[DriftEntry] = []
    unchanged = 0
    for name in sorted(set(locked) | set(resolved)):
        old, new = locked.get(name), resolved.get(name)
        if old is None:
            kind = "added"
        elif new is None:
            kind = "removed"
        elif new.version > old.version:
            kind = "upgraded"
        elif new.version < old.version:
            kind = "downgraded"
        elif new.hashes != old.hashes:
            kind = "hash_mismatch"
        else:
            unchanged += 1
            continue
        entries.append(
            DriftEntry(
                name=name,
                kind=kind,
                locked_version=None if old is None else str(old.version),
                resolved_version=None if new is None else str(new.version),
                locked_hashes=() if old is None else tuple(sorted(old.hashes)),
                resolved_hashes=() if new is None else tuple(sorted(new.hashes)),
            )
        )
    return DriftReport(tuple(entries), unchanged)


def _summary(report: DriftReport) -> dict[str, int]:
    return {**report.counts(), "unchanged": report.unchanged}


def _details(entry: DriftEntry) -> str:
    if entry.kind != "hash_mismatch":
        return ""
    missing = sorted(set(entry.locked_hashes) - set(entry.resolved_hashes))
    unexpected = sorted(set(entry.resolved_hashes) - set(entry.locked_hashes))
    parts = []
    if missing:
        parts.append("missing " + ", ".join(f"`{value}`" for value in missing))
    if unexpected:
        parts.append("unexpected " + ", ".join(f"`{value}`" for value in unexpected))
    return "; ".join(parts)


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown table followed by a summary line."""
    lines = ["# Lockfile drift report", ""]
    if report.has_drift:
        lines += ["| Package | Change | Locked | Resolved | Details |", "| --- | --- | --- | --- | --- |"]
        for entry in report.entries:
            cells = [entry.name, entry.kind, entry.locked_version or "-", entry.resolved_version or "-", _details(entry)]
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("No drift detected.")
    summary = ", ".join(f"{count} {kind}" for kind, count in _summary(report).items())
    lines += ["", f"Summary: {summary}.", ""]
    return "\n".join(lines)


def render_json(report: DriftReport) -> str:
    """Render ``report`` as indented JSON with sorted keys."""
    payload = {
        "drift": [
            {
                "kind": entry.kind,
                "locked_hashes": list(entry.locked_hashes),
                "locked_version": entry.locked_version,
                "name": entry.name,
                "resolved_hashes": list(entry.resolved_hashes),
                "resolved_version": entry.resolved_version,
            }
            for entry in report.entries
        ],
        "summary": _summary(report),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
