"""Parse pinned ``requirements`` lockfiles and report drift between two of them.

A lockfile is the ``pip-compile --generate-hashes`` style format::

    # comment
    requests==2.31.0 \\
        --hash=sha256:aaaa \\
        --hash=sha256:bbbb
    idna==3.6 ; python_version >= "3.8"

Every requirement must be an exact ``==`` pin.  Option lines such as
``--index-url`` are ignored and environment markers after ``;`` are dropped.

:func:`detect_drift` compares a baseline lockfile with a current one and
classifies every differing pin as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash_mismatch`` (same version, different hash set when
both sides list hashes).  Reports render to Markdown or JSON with changes
sorted by package name, so identical inputs always produce identical output.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from repo_ready.semver_solver_l23_d01 import Version, canonicalize_name

__all__ = [
    "CHANGE_KINDS",
    "DriftReport",
    "LockedPin",
    "LockfileError",
    "PinDrift",
    "detect_drift",
    "parse_lockfile",
    "render_json",
    "render_markdown",
]

ChangeKind = Literal["added", "removed", "upgraded", "downgraded", "hash_mismatch"]
CHANGE_KINDS: tuple[ChangeKind, ...] = (
    "added",
    "removed",
    "upgraded",
    "downgraded",
    "hash_mismatch",
)

_COMMENT_RE = re.compile(r"(?:^|\s+)#.*$")
_HASH_RE = re.compile(r"--hash[=\s]\s*(\S+)")
_PIN_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?"
    r"\s*==\s*(?P<version>[^\s;]+)"
)


class LockfileError(ValueError):
    """Raised for a lockfile line that is not a valid exact pin."""

    def __init__(self, line_number: int, message: str) -> None:
        self.line_number = line_number
        super().__init__(f"line {line_number}: {message}")


@dataclass(frozen=True)
class LockedPin:
    """One pinned package: canonical name, exact version and allowed hashes."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PinDrift:
    """A pin that differs between the baseline and the current lockfile."""

    name: str
    kind: ChangeKind
    old_version: str | None
    new_version: str | None
    old_hashes: tuple[str, ...] = ()
    new_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriftReport:
    """All differing pins sorted by name, plus the number of unchanged pins."""

    changes: tuple[PinDrift, ...] = ()
    unchanged: int = 0

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.changes, key=lambda change: (change.name, change.kind)))
        object.__setattr__(self, "changes", ordered)

    @property
    def has_drift(self) -> bool:
        return bool(self.changes)

    def counts(self) -> dict[str, int]:
        return {kind: sum(change.kind == kind for change in self.changes) for kind in CHANGE_KINDS}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Strip comments and join backslash continuations, keeping start line numbers."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT_RE.sub("", raw).rstrip()
        if not buffer:
            start = number
        continued = line.endswith("\\")
        buffer.append(line.removesuffix("\\"))
        if not continued:
            lines.append((start, " ".join(buffer).strip()))
            buffer = []
    if buffer:
        lines.append((start, " ".join(buffer).strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by canonical package name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if not line or line.startswith("-"):
            continue
        hashes = frozenset(_HASH_RE.findall(line))
        requirement = _HASH_RE.sub("", line).split(";", 1)[0].strip()
        match = _PIN_RE.fullmatch(requirement)
        if match is None:
            raise LockfileError(number, f"expected an exact 'name==version' pin: {requirement!r}")
        try:
            Version.parse(match["version"])
        except ValueError as exc:
            raise LockfileError(number, str(exc)) from None
        name = canonicalize_name(match["name"])
        if name in pins:
            raise LockfileError(number, f"duplicate pin for {name!r}")
        pins[name] = LockedPin(name, match["version"], hashes)
    return pins


def _compare(old: LockedPin, new: LockedPin) -> ChangeKind | None:
    old_version, new_version = Version.parse(old.version), Version.parse(new.version)
    if new_version > old_version:
        return "upgraded"
    if new_version < old_version:
        return "downgraded"
    if old.hashes and new.hashes and old.hashes != new.hashes:
        return "hash_mismatch"
    return None


def detect_drift(
    baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]
) -> DriftReport:
    """Classify how ``current`` pins differ from ``baseline`` pins."""
    old_pins = {canonicalize_name(name): pin for name, pin in baseline.items()}
    new_pins = {canonicalize_name(name): pin for name, pin in current.items()}
    changes: list[PinDrift] = []
    unchanged = 0
    for name in sorted(old_pins.keys() | new_pins.keys()):
        old, new = old_pins.get(name), new_pins.get(name)
        if old is None or new is None:
            kind: ChangeKind | None = "added" if old is None else "removed"
        else:
            kind = _compare(old, new)
        if kind is None:
            unchanged += 1
            continue
        changes.append(
            PinDrift(
                name=name,
                kind=kind,
                old_version=old.version if old else None,
                new_version=new.version if new else None,
                old_hashes=tuple(sorted(old.hashes)) if old else (),
                new_hashes=tuple(sorted(new.hashes)) if new else (),
            )
        )
    return DriftReport(tuple(changes), unchanged)


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON (trailing newline included)."""
    payload = {
        "has_drift": report.has_drift,
        "summary": {**report.counts(), "unchanged": report.unchanged},
        "changes": [
            {
                "name": change.name,
                "change": change.kind,
                "old_version": change.old_version,
                "new_version": change.new_version,
                "old_hashes": list(change.old_hashes),
                "new_hashes": list(change.new_hashes),
            }
            for change in report.changes
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary followed by a per-package table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append(f"No drift detected ({report.unchanged} pins unchanged).")
        return "\n".join(lines) + "\n"
    lines += ["| Change | Count |", "| --- | ---: |"]
    lines += [f"| {kind} | {count} |" for kind, count in report.counts().items() if count]
    lines += [f"| unchanged | {report.unchanged} |", ""]
    lines += ["| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
    lines += [
        f"| {change.name} | {change.kind} | {change.old_version or '-'} | {change.new_version or '-'} |"
        for change in report.changes
    ]
    return "\n".join(lines) + "\n"
