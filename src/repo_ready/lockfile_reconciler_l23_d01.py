"""Requirements lockfile parsing and drift reconciliation.

Standard library only.  :func:`parse_lockfile` reads pip-style
``name==version --hash=sha256:...`` lines.  :func:`reconcile` compares a
baseline lock with a current lock and classifies every package as

* ``added`` - pinned only in the current lock,
* ``removed`` - pinned only in the baseline,
* ``upgraded`` / ``downgraded`` - same name, higher / lower PEP 440 version,
* ``hash_mismatch`` - same version, but the set of sha256 hashes differs.

Packages whose pins are identical are not reported.  Reports render to
Markdown or JSON with entries sorted by package name, so output is stable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .semver_solver_l23_d01 import Version, VersionError, normalize_name, parse_version

__all__ = [
    "DriftEntry",
    "DriftReport",
    "LockPin",
    "LockfileError",
    "parse_lockfile",
    "reconcile",
    "render_json",
    "render_markdown",
]

KINDS = ("added", "removed", "upgraded", "downgraded", "hash_mismatch")
_HASH_RE = re.compile(r"^--hash[= ](?P<alg>[A-Za-z0-9_-]+):(?P<digest>[0-9a-fA-F]+)$")
_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[^\s;\\]+)$")


class LockfileError(ValueError):
    """Raised for malformed lockfile content."""


@dataclass(frozen=True)
class LockPin:
    """An exact pin with its name normalised per PEP 503."""

    name: str
    version: str
    hashes: tuple[str, ...]


@dataclass(frozen=True)
class DriftEntry:
    """One classified difference between baseline and current locks."""

    name: str
    kind: str
    baseline_version: str | None
    current_version: str | None
    detail: str = ""


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name then kind."""

    entries: tuple[DriftEntry, ...] = field(default_factory=tuple)

    @property
    def clean(self) -> bool:
        return not self.entries

    def counts(self) -> dict[str, int]:
        result = {kind: 0 for kind in KINDS}
        for entry in self.entries:
            result[entry.kind] += 1
        return result


def _parse_pin_line(line: str, number: int) -> LockPin:
    body, *hash_parts = line.split("--hash")
    body = body.strip()
    match = _PIN_RE.match(body)
    if match is None:
        raise LockfileError(f"line {number}: expected 'name==version', got {line.strip()!r}")
    try:
        name = normalize_name(match["name"])
        parse_version(match["version"])
    except (ValueError, VersionError) as exc:
        raise LockfileError(f"line {number}: {exc}") from exc
    hashes: list[str] = []
    for part in hash_parts:
        hash_match = _HASH_RE.match("--hash" + part.strip())
        if hash_match is None:
            raise LockfileError(f"line {number}: malformed hash option {part.strip()!r}")
        hashes.append(f"{hash_match['alg'].lower()}:{hash_match['digest'].lower()}")
    return LockPin(name, match["version"], tuple(sorted(set(hashes))))


def parse_lockfile(text: str) -> dict[str, LockPin]:
    """Parse lockfile text into ``{normalised_name: LockPin}``.

    Blank lines and ``#`` comments are skipped, and a trailing backslash joins
    a line with the next one.  Raises :class:`LockfileError` for non-string
    input, unsupported requirement syntax, malformed hashes, invalid versions,
    or a package pinned twice with different versions.
    """
    if not isinstance(text, str):
        raise LockfileError(f"lockfile must be text, got {type(text).__name__}")
    logical: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        logical.append((start, buffer))
        buffer = ""
    if buffer:
        logical.append((start, buffer))

    pins: dict[str, LockPin] = {}
    for number, line in logical:
        pin = _parse_pin_line(line, number)
        if pin.name in pins and pins[pin.name].version != pin.version:
            raise LockfileError(
                f"line {number}: {pin.name} pinned twice ({pins[pin.name].version} and {pin.version})"
            )
        if pin.name in pins:
            merged = tuple(sorted(set(pins[pin.name].hashes) | set(pin.hashes)))
            pin = LockPin(pin.name, pin.version, merged)
        pins[pin.name] = pin
    return pins


def _version_key(text: str) -> Version:
    return parse_version(text)


def reconcile(
    baseline: Mapping[str, LockPin], current: Mapping[str, LockPin]
) -> DriftReport:
    """Classify differences between two parsed lockfiles."""
    entries: list[DriftEntry] = []
    for name in sorted(set(baseline) | set(current)):
        old = baseline.get(name)
        new = current.get(name)
        if old is None and new is not None:
            entries.append(DriftEntry(name, "added", None, new.version))
        elif new is None and old is not None:
            entries.append(DriftEntry(name, "removed", old.version, None))
        elif old is not None and new is not None:
            old_v, new_v = _version_key(old.version), _version_key(new.version)
            if new_v > old_v:
                entries.append(DriftEntry(name, "upgraded", old.version, new.version))
            elif new_v < old_v:
                entries.append(DriftEntry(name, "downgraded", old.version, new.version))
            elif old.hashes != new.hashes:
                detail = (
                    f"baseline hashes {list(old.hashes)} differ from current "
                    f"hashes {list(new.hashes)}"
                )
                entries.append(
                    DriftEntry(name, "hash_mismatch", old.version, new.version, detail)
                )
    return DriftReport(tuple(entries))


def _cell(text: str | None) -> str:
    return "-" if text is None else text


def render_markdown(report: DriftReport) -> str:
    """Render the report as a Markdown table sorted by package name."""
    lines = ["# Lockfile drift report", ""]
    if report.clean:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    summary = ", ".join(f"{kind}: {counts[kind]}" for kind in KINDS)
    lines.append(f"Summary: {summary}")
    lines.append("")
    lines.append("| Package | Change | Baseline | Current | Detail |")
    lines.append("| --- | --- | --- | --- | --- |")
    for entry in sorted(report.entries, key=lambda e: (e.name, e.kind)):
        lines.append(
            f"| {entry.name} | {entry.kind} | {_cell(entry.baseline_version)} | "
            f"{_cell(entry.current_version)} | {entry.detail or '-'} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render the report as JSON with sorted keys and entries sorted by name."""
    payload = {
        "clean": report.clean,
        "counts": report.counts(),
        "entries": [
            {
                "name": entry.name,
                "kind": entry.kind,
                "baseline_version": entry.baseline_version,
                "current_version": entry.current_version,
                "detail": entry.detail,
            }
            for entry in sorted(report.entries, key=lambda e: (e.name, e.kind))
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
