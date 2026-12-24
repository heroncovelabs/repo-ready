"""Parse pinned requirements lock files and reconcile them with a resolved set.

Pure standard library. Public surface:

- ``parse_lock(text)``: reads ``name==version [--hash=...]`` pins (continuation
  lines and comments supported) into ``{canonical_name: LockPin}``. Malformed
  pin lines raise ``ValueError``; option lines (``-r``, ``--index-url`` ...) are skipped.
- ``reconcile(lock_text, resolved, resolved_hashes=None)``: classifies every
  package as ``added``, ``removed``, ``upgraded``, ``downgraded`` or
  ``hash_mismatch`` and returns a ``DriftReport``.
- ``DriftReport.to_markdown()`` / ``DriftReport.to_json()``: deterministic
  rendering, entries sorted by canonical package name.

Package names are canonicalised per PEP 503 (lower case, runs of ``-_.`` become ``-``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Mapping

from repo_ready.semver_solver_l23_a01 import parse_version

__all__ = ["LockPin", "DriftEntry", "DriftReport", "canonical_name", "parse_lock", "reconcile"]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash_mismatch"
KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_PIN_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*===?\s*([^\s;,]+)\s*(?:;.*)?$")
_HASH_RE = re.compile(r"^--hash=(sha256:[0-9a-fA-F]{64})$")


@dataclass(frozen=True)
class LockPin:
    """One pinned requirement: canonical name, exact version text, sorted hash digests."""

    name: str
    version: str
    hashes: tuple[str, ...]


@dataclass(frozen=True)
class DriftEntry:
    """One drift finding. ``locked``/``resolved`` are version texts (``None`` when absent)."""

    name: str
    kind: str
    locked: str | None
    resolved: str | None
    detail: str


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name then kind."""

    entries: tuple[DriftEntry, ...]

    @property
    def clean(self) -> bool:
        return not self.entries

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(e for e in self.entries if e.kind == kind)

    def to_json(self) -> str:
        """Render as JSON with sorted keys; identical input gives identical output."""
        payload = {
            "clean": self.clean,
            "entries": [
                {
                    "name": e.name,
                    "kind": e.kind,
                    "locked": e.locked,
                    "resolved": e.resolved,
                    "detail": e.detail,
                }
                for e in self.entries
            ],
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        """Render as a Markdown table sorted by package name."""
        lines = ["# Lockfile drift report", ""]
        if self.clean:
            lines.append("No drift detected.")
            return "\n".join(lines) + "\n"
        lines.append("| Package | Change | Locked | Resolved | Detail |")
        lines.append("| --- | --- | --- | --- | --- |")
        for e in self.entries:
            cells = [
                e.name,
                e.kind,
                e.locked or "-",
                e.resolved or "-",
                e.detail.replace("|", "\\|"),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


def canonical_name(name: object) -> str:
    """Return the PEP 503 canonical form of a package name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def parse_lock(text: object) -> dict[str, LockPin]:
    """Parse a pinned requirements file into ``{canonical_name: LockPin}``."""
    if not isinstance(text, str):
        raise ValueError("lock text must be a string")
    pins: dict[str, LockPin] = {}
    for lineno, line in _logical_lines(text):
        tokens = line.split()
        if tokens[0].startswith("-"):
            continue  # option lines (index URLs, -r includes) carry no pins
        requirement = line.split(" --hash", 1)[0].strip()
        match = _PIN_RE.match(requirement)
        if match is None:
            raise ValueError(f"line {lineno}: expected an exact 'name==version' pin")
        name = canonical_name(match.group(1))
        version = match.group(2)
        try:
            parse_version(version)
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc}") from None
        hashes = []
        for token in tokens:
            hash_match = _HASH_RE.match(token)
            if hash_match:
                hashes.append(hash_match.group(1).lower())
        if name in pins:
            raise ValueError(f"line {lineno}: duplicate pin for {name}")
        pins[name] = LockPin(name, version, tuple(sorted(set(hashes))))
    return pins


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations, strip comments, keep the first physical line number."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        stripped = re.sub(r"(?:^|\s)#.*$", "", raw).rstrip()
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(stripped)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            lines.append((start, joined))
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            lines.append((start, joined))
    return lines


def reconcile(
    lock_text: str,
    resolved: Mapping[str, str],
    resolved_hashes: Mapping[str, object] | None = None,
) -> DriftReport:
    """Compare a lock file with resolved versions and optional resolved hash digests.

    ``resolved`` maps package name to version text. ``resolved_hashes`` maps
    package name to an iterable of ``sha256:`` digests; when a package is at the
    same version on both sides and both hash sets are known, differing sets are
    reported as ``hash_mismatch``.
    """
    locked = parse_lock(lock_text)
    wanted: dict[str, str] = {}
    for name, version in resolved.items():
        key = canonical_name(name)
        if key in wanted:
            raise ValueError(f"duplicate resolved package {key}")
        parse_version(version)
        wanted[key] = version
    hashes: dict[str, tuple[str, ...]] = {}
    for name, digests in (resolved_hashes or {}).items():
        key = canonical_name(name)
        hashes[key] = tuple(sorted({str(d).lower() for d in digests}))

    entries: list[DriftEntry] = []
    for name in sorted(set(locked) | set(wanted)):
        pin = locked.get(name)
        new = wanted.get(name)
        if pin is None:
            entries.append(DriftEntry(name, ADDED, None, new, f"{name}=={new} is not in the lock file"))
            continue
        if new is None:
            entries.append(DriftEntry(name, REMOVED, pin.version, None, f"{name}=={pin.version} is no longer resolved"))
            continue
        order = _compare(pin.version, new)
        if order < 0:
            entries.append(DriftEntry(name, UPGRADED, pin.version, new, f"{pin.version} -> {new}"))
        elif order > 0:
            entries.append(DriftEntry(name, DOWNGRADED, pin.version, new, f"{pin.version} -> {new}"))
        elif name in hashes and pin.hashes and hashes[name] != pin.hashes:
            entries.append(
                DriftEntry(name, HASH_MISMATCH, pin.version, new, "hash digests differ from the lock file")
            )
    return DriftReport(tuple(sorted(entries, key=lambda e: (e.name, e.kind))))


def _compare(locked: str, resolved: str) -> int:
    """Return -1, 0 or 1 comparing ``locked`` with ``resolved`` as PEP 440 versions."""
    a, b = parse_version(locked), parse_version(resolved)
    if a < b:
        return -1
    if a > b:
        return 1
    return 0
