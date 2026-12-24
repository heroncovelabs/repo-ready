"""Requirements lockfile parser and drift reconciler.

:func:`parse_lockfile` reads pip-style ``requirements.lock`` text (``name==version``
pins with optional ``--hash=algo:digest`` options, ``\\`` line continuations,
comments and environment markers).  :func:`detect_drift` compares two
lockfiles (or a lockfile and a resolver result from
:func:`repo_ready.semver_solver_l23_a01.resolve`) and classifies every
package as ``added``, ``removed``, ``upgraded``, ``downgraded``,
``hash-mismatch`` or ``unchanged``.

Reports render deterministically as Markdown (:func:`render_markdown`) or
JSON (:func:`render_json`), always sorted by canonical package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.semver_solver_l23_a01 import (
    InvalidVersion,
    Version,
    canonicalize_name,
    parse_version,
)

__all__ = [
    "ADDED",
    "DOWNGRADED",
    "DRIFT_KINDS",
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
    "pins_from_resolution",
    "render_json",
    "render_markdown",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
UNCHANGED = "unchanged"

#: Drift kinds in report order; ``unchanged`` is not drift.
DRIFT_KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

REPORT_VERSION = 1


class LockParseError(ValueError):
    """Raised for malformed lockfile lines; ``line`` is 1-based."""

    def __init__(self, message: str, line: int) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()
    marker: str = ""

    @property
    def key(self) -> str:
        return canonicalize_name(self.name)

    @property
    def parsed_version(self) -> Version:
        return parse_version(self.version)


_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[[^\]]*\])?\s*"
    r"===?\s*(?P<version>[^\s;\\]+)\s*$"
)
_HASH_RE = re.compile(r"^--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[0-9A-Fa-f]+)$")
_OPTION_RE = re.compile(r"--hash[=\s]\s*\S+")


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw
        if not buffer:
            start = number
        # Strip comments (a '#' at line start or preceded by whitespace).
        line = re.sub(r"(^|\s)#.*$", "", line)
        if line.rstrip().endswith("\\"):
            buffer.append(line.rstrip()[:-1])
            continue
        buffer.append(line)
        yield start, " ".join(part.strip() for part in buffer).strip()
        buffer = []
    if buffer:
        yield start, " ".join(part.strip() for part in buffer).strip()


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into ``{canonical name: LockedPin}``.

    Only exact ``==``/``===`` pins are accepted.  Global option lines such as
    ``--index-url`` or ``-r`` are ignored.  Raises :class:`LockParseError`
    for unpinned requirements, invalid versions, malformed hashes or a
    package pinned twice.
    """
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if not line:
            continue
        if line.startswith("-"):
            continue
        hashes: set[str] = set()
        for option in _OPTION_RE.findall(line):
            match = _HASH_RE.match(option)
            if match is None:
                raise LockParseError("malformed --hash option", number)
            hashes.add(f"{match.group('algo').lower()}:{match.group('digest').lower()}")
        requirement, _, marker = _OPTION_RE.sub("", line).partition(";")
        requirement, marker = requirement.strip(), " ".join(marker.split())
        if "--" in requirement or "--" in marker:
            raise LockParseError("unsupported option on requirement line", number)
        match = _PIN_RE.match(requirement)
        if match is None:
            raise LockParseError("requirement is not an exact '==' pin", number)
        version = match.group("version")
        try:
            parse_version(version)
        except InvalidVersion as exc:
            raise LockParseError(str(exc), number) from exc
        pin = LockedPin(match.group("name"), version, frozenset(hashes), marker)
        if pin.key in pins:
            raise LockParseError(f"duplicate pin for {pin.key!r}", number)
        pins[pin.key] = pin
    return dict(sorted(pins.items()))


def pins_from_resolution(resolution: Mapping[str, Version | str]) -> dict[str, LockedPin]:
    """Convert a resolver result into hash-less pins for drift comparison."""
    pins = {}
    for name, version in resolution.items():
        pin = LockedPin(canonicalize_name(name), str(version))
        pins[pin.key] = pin
    return dict(sorted(pins.items()))


@dataclass(frozen=True)
class DriftEntry:
    """How one package differs between the old and new lock."""

    name: str
    kind: str
    old_version: str | None = None
    new_version: str | None = None
    missing_hashes: tuple[str, ...] = ()
    extra_hashes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "missing_hashes": list(self.missing_hashes),
            "extra_hashes": list(self.extra_hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    """All entries, sorted by package name."""

    entries: tuple[DriftEntry, ...]

    @property
    def drift(self) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind != UNCHANGED)

    @property
    def has_drift(self) -> bool:
        return bool(self.drift)

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == kind)

    def counts(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in DRIFT_KINDS + (UNCHANGED,)}

    def to_dict(self, include_unchanged: bool = False) -> dict[str, object]:
        entries = self.entries if include_unchanged else self.drift
        return {
            "version": REPORT_VERSION,
            "has_drift": self.has_drift,
            "counts": self.counts(),
            "entries": [entry.to_dict() for entry in entries],
        }


def _as_pins(value: Mapping[str, LockedPin] | str) -> dict[str, LockedPin]:
    if isinstance(value, str):
        return parse_lockfile(value)
    return {canonicalize_name(name): pin for name, pin in value.items()}


def detect_drift(
    old: Mapping[str, LockedPin] | str,
    new: Mapping[str, LockedPin] | str,
) -> DriftReport:
    """Classify differences from ``old`` to ``new`` (lock text or parsed pins).

    Versions are compared per PEP 440, so ``1.0`` and ``1.0.0`` are equal.
    For equal versions a ``hash-mismatch`` is reported when both sides list
    hashes and the sets differ; a side without hashes is not compared.
    """
    old_pins, new_pins = _as_pins(old), _as_pins(new)
    entries = []
    for key in sorted(set(old_pins) | set(new_pins)):
        before, after = old_pins.get(key), new_pins.get(key)
        if before is None:
            assert after is not None
            entries.append(DriftEntry(key, ADDED, None, after.version))
            continue
        if after is None:
            entries.append(DriftEntry(key, REMOVED, before.version, None))
            continue
        old_v, new_v = before.parsed_version, after.parsed_version
        if new_v > old_v:
            entries.append(DriftEntry(key, UPGRADED, before.version, after.version))
        elif new_v < old_v:
            entries.append(DriftEntry(key, DOWNGRADED, before.version, after.version))
        elif before.hashes and after.hashes and before.hashes != after.hashes:
            entries.append(
                DriftEntry(
                    key,
                    HASH_MISMATCH,
                    before.version,
                    after.version,
                    missing_hashes=tuple(sorted(before.hashes - after.hashes)),
                    extra_hashes=tuple(sorted(after.hashes - before.hashes)),
                )
            )
        else:
            entries.append(DriftEntry(key, UNCHANGED, before.version, after.version))
    return DriftReport(tuple(entries))


def render_json(report: DriftReport, include_unchanged: bool = False) -> str:
    """Render ``report`` as stable, indented JSON ending with a newline."""
    return json.dumps(report.to_dict(include_unchanged), indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    if value is None:
        return "-"
    return value.replace("|", "\\|")


def render_markdown(report: DriftReport, include_unchanged: bool = False) -> str:
    """Render ``report`` as a Markdown summary plus a table sorted by name."""
    counts = report.counts()
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
    else:
        summary = ", ".join(f"{counts[kind]} {kind}" for kind in DRIFT_KINDS if counts[kind])
        lines.append(f"Drift detected: {summary}.")
    entries = report.entries if include_unchanged else report.drift
    if entries:
        lines += ["", "| Package | Change | Old | New | Details |", "| --- | --- | --- | --- | --- |"]
        for entry in entries:
            details = []
            if entry.missing_hashes:
                details.append("missing " + ", ".join(f"`{h}`" for h in entry.missing_hashes))
            if entry.extra_hashes:
                details.append("unexpected " + ", ".join(f"`{h}`" for h in entry.extra_hashes))
            lines.append(
                f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.old_version)} | "
                f"{_cell(entry.new_version)} | {'; '.join(details) or '-'} |"
            )
    return "\n".join(lines) + "\n"
