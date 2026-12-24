"""Parse pinned requirements lockfiles and report drift between two of them.

:func:`parse_lockfile` reads ``requirements.txt``-style lockfiles in which
every requirement is an exact ``name==version`` pin, optionally followed by
``--hash=algo:digest`` options and backslash line continuations.  Comments,
blank lines, environment markers and other pip options (``-r``,
``--index-url`` ...) are ignored; unpinned or duplicate requirements raise
``ValueError``.

:func:`detect_drift` compares a baseline lockfile with a current one and
classifies every changed pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different hashes).
Versions are compared with PEP 440 ordering, so ``1.0`` and ``1.0.0`` are the
same pin.  :func:`render_markdown` and :func:`render_json` produce reports
sorted by package name whose text depends only on the drift entries.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .semver_solver_l23_c01 import Version, canonicalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftEntry",
    "LockedPin",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

CHANGE_KINDS = ("added", "removed", "upgraded", "downgraded", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?:\[[^\]]*\])?==(?P<version>[^\s;]+)$"
)
_HASH_RE = re.compile(r"^[a-z0-9]+:[0-9a-f]+$")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


@dataclass(frozen=True)
class LockedPin:
    """One exact pin from a lockfile."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DriftEntry:
    """A pin that differs between the baseline and the current lockfile."""

    name: str
    change: str
    old_version: str | None
    new_version: str | None
    hashes_added: tuple[str, ...] = ()
    hashes_removed: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "change": self.change,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "hashes_added": list(self.hashes_added),
            "hashes_removed": list(self.hashes_removed),
        }


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Return canonical name -> :class:`LockedPin`, sorted by name."""
    pins: dict[str, LockedPin] = {}
    for line_no, line in _logical_lines(text):
        tokens = line.split()
        if tokens[0].startswith("-") and not tokens[0].startswith("--hash"):
            continue
        hashes = set()
        requirement_parts = []
        for token in tokens:
            if token.startswith("--hash="):
                digest = token[len("--hash="):].lower()
                if not _HASH_RE.match(digest):
                    raise ValueError(f"line {line_no}: malformed hash {digest!r}")
                hashes.add(digest)
            else:
                requirement_parts.append(token)
        requirement = "".join(requirement_parts).split(";", 1)[0]
        match = _PIN_RE.match(requirement)
        if match is None:
            raise ValueError(f"line {line_no}: expected an exact 'name==version' pin, got {requirement!r}")
        Version.parse(match["version"])
        name = canonicalize_name(match["name"])
        if name in pins:
            raise ValueError(f"line {line_no}: duplicate pin for {name!r}")
        pins[name] = LockedPin(name, match["version"], frozenset(hashes))
    return dict(sorted(pins.items()))


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    """Yield ``(first line number, joined line)`` without comments or blanks."""
    buffer: list[str] = []
    start = 0
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = line_no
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


def detect_drift(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> list[DriftEntry]:
    """Classify every pin that differs between ``baseline`` and ``current``.

    Unchanged pins are omitted; the result is sorted by package name.
    """
    old = {canonicalize_name(pin.name): pin for pin in baseline.values()}
    new = {canonicalize_name(pin.name): pin for pin in current.values()}
    entries = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before is None:
            entries.append(DriftEntry(name, "added", None, after.version))
            continue
        if after is None:
            entries.append(DriftEntry(name, "removed", before.version, None))
            continue
        old_version, new_version = Version.parse(before.version), Version.parse(after.version)
        if new_version > old_version:
            entries.append(DriftEntry(name, "upgraded", before.version, after.version))
        elif new_version < old_version:
            entries.append(DriftEntry(name, "downgraded", before.version, after.version))
        elif before.hashes != after.hashes:
            entries.append(
                DriftEntry(
                    name,
                    "hash-mismatch",
                    before.version,
                    after.version,
                    hashes_added=tuple(sorted(after.hashes - before.hashes)),
                    hashes_removed=tuple(sorted(before.hashes - after.hashes)),
                )
            )
    return entries


def _summary(entries: Iterable[DriftEntry]) -> dict[str, int]:
    counts = dict.fromkeys(CHANGE_KINDS, 0)
    for entry in entries:
        counts[entry.change] += 1
    return counts


def _sorted(entries: Iterable[DriftEntry]) -> list[DriftEntry]:
    return sorted(entries, key=lambda entry: (entry.name, entry.change))


def render_markdown(entries: Iterable[DriftEntry]) -> str:
    """Render a Markdown drift report with one table row per package."""
    ordered = _sorted(entries)
    lines = ["# Lockfile drift report", ""]
    if not ordered:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    lines += ["| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    for entry in ordered:
        lines.append(f"| {entry.name} | {entry.change} | {entry.old_version or '-'} | {entry.new_version or '-'} |")
    summary = ", ".join(f"{count} {kind}" for kind, count in _summary(ordered).items())
    lines += ["", f"Summary: {summary}"]
    return "\n".join(lines) + "\n"


def render_json(entries: Iterable[DriftEntry]) -> str:
    """Render a JSON drift report with sorted keys and changes sorted by package."""
    ordered = _sorted(entries)
    payload = {"changes": [entry.to_dict() for entry in ordered], "summary": _summary(ordered)}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
