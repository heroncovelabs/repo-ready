"""Parse pip ``requirements.lock`` files and report drift between two of them.

:func:`parse_lockfile` understands the hash-pinned format written by
``pip-compile --generate-hashes`` and similar tools::

    # comment
    pytest==9.1.1 \\
        --hash=sha256:37a8... \\
        --hash=sha256:9f1c...
    packaging==26.3 --hash=sha256:d719...  # inline comment

Backslash continuations are joined, comments and global option lines
(``--index-url``, ``-r other.txt`` ...) are skipped and environment markers
are ignored.  Only exact pins (``==`` or ``===``) are accepted.

:func:`diff_lockfiles` compares a *baseline* lock with a *current* one and
classifies each package as ``added``, ``removed``, ``upgraded``,
``downgraded``, ``changed`` (versions differ but are not PEP 440 comparable)
or ``hash-mismatch`` (same version, different hashes).  Hashes are compared
only when both sides record some, so a lock without hashes can be reconciled
against a resolver result.  :func:`drift_from_resolution` does exactly that.

Reports render deterministically to Markdown and JSON, sorted by package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_c01 import InvalidVersion, Version, normalize_name

__all__ = [
    "DRIFT_KINDS",
    "DriftEntry",
    "DriftReport",
    "LockedPin",
    "LockfileParseError",
    "diff_lockfiles",
    "drift_from_resolution",
    "parse_lockfile",
    "reconcile_lockfiles",
    "render_json",
    "render_markdown",
]

DRIFT_KINDS = ("added", "removed", "upgraded", "downgraded", "changed", "hash-mismatch")

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*"
    r"(?P<op>===|==)\s*(?P<version>[^\s;\\]+)"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9]+):(?P<digest>[A-Fa-f0-9]+)")


class LockfileParseError(ValueError):
    """Raised for lockfile lines that are not exact pins."""

    def __init__(self, line_number: int, line: str, reason: str) -> None:
        self.line_number = line_number
        self.line = line
        super().__init__(f"line {line_number}: {reason}: {line!r}")


@dataclass(frozen=True)
class LockedPin:
    """One pinned distribution; ``hashes`` holds ``"algo:digest"`` strings."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0] if not raw.lstrip().startswith("#") else ""
        line = line.rstrip()
        if not buffer:
            start = number
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        if buffer.strip():
            lines.append((start, buffer.strip()))
        buffer = ""
    if buffer.strip():
        lines.append((start, buffer.strip()))
    return lines


def parse_lockfile(text: str) -> dict[str, LockedPin]:
    """Parse lockfile ``text`` into pins keyed by normalised name."""
    pins: dict[str, LockedPin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-"):
            continue  # global options such as --index-url or -r
        match = _PIN_RE.match(line)
        if match is None:
            raise LockfileParseError(number, line, "expected an exact '==' pin")
        name = normalize_name(match.group("name"))
        if name in pins:
            raise LockfileParseError(number, line, f"duplicate pin for {name}")
        hashes = frozenset(
            f"{m.group('algo').lower()}:{m.group('digest').lower()}" for m in _HASH_RE.finditer(line)
        )
        pins[name] = LockedPin(name=name, version=match.group("version"), hashes=hashes)
    return pins


@dataclass(frozen=True)
class DriftEntry:
    """Drift of a single package between the baseline and the current lock."""

    name: str
    kind: str
    baseline_version: str | None = None
    current_version: str | None = None
    added_hashes: tuple[str, ...] = ()
    removed_hashes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "baseline_version": self.baseline_version,
            "current_version": self.current_version,
            "added_hashes": list(self.added_hashes),
            "removed_hashes": list(self.removed_hashes),
        }


@dataclass(frozen=True)
class DriftReport:
    """All drift entries, sorted by package name, plus unchanged packages."""

    entries: tuple[DriftEntry, ...] = ()
    unchanged: tuple[str, ...] = field(default=())

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        if kind not in DRIFT_KINDS:
            raise ValueError(f"unknown drift kind: {kind!r}")
        return tuple(entry for entry in self.entries if entry.kind == kind)

    def counts(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in DRIFT_KINDS}

    def to_dict(self) -> dict[str, object]:
        return {
            "has_drift": self.has_drift,
            "summary": self.counts(),
            "entries": [entry.to_dict() for entry in self.entries],
            "unchanged": list(self.unchanged),
        }


def _compare(name: str, old: LockedPin, new: LockedPin) -> DriftEntry | None:
    if old.version != new.version:
        try:
            old_v, new_v = Version.parse(old.version), Version.parse(new.version)
        except InvalidVersion:
            kind = "changed"
        else:
            kind = "upgraded" if new_v > old_v else "downgraded" if new_v < old_v else None
        if kind is not None:
            return DriftEntry(name, kind, old.version, new.version)
    if old.hashes and new.hashes and old.hashes != new.hashes:
        return DriftEntry(
            name,
            "hash-mismatch",
            old.version,
            new.version,
            added_hashes=tuple(sorted(new.hashes - old.hashes)),
            removed_hashes=tuple(sorted(old.hashes - new.hashes)),
        )
    return None


def diff_lockfiles(baseline: Mapping[str, LockedPin], current: Mapping[str, LockedPin]) -> DriftReport:
    """Classify the differences between two parsed lockfiles."""
    old = {normalize_name(name): pin for name, pin in baseline.items()}
    new = {normalize_name(name): pin for name, pin in current.items()}
    entries: list[DriftEntry] = []
    unchanged: list[str] = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            entries.append(DriftEntry(name, "removed", baseline_version=old[name].version))
        elif name not in old:
            entries.append(DriftEntry(name, "added", current_version=new[name].version))
        else:
            entry = _compare(name, old[name], new[name])
            if entry is None:
                unchanged.append(name)
            else:
                entries.append(entry)
    return DriftReport(entries=tuple(entries), unchanged=tuple(unchanged))


def reconcile_lockfiles(baseline_text: str, current_text: str) -> DriftReport:
    """Parse two lockfile texts and diff them."""
    return diff_lockfiles(parse_lockfile(baseline_text), parse_lockfile(current_text))


def drift_from_resolution(locked: Mapping[str, LockedPin], resolved: Mapping[str, str]) -> DriftReport:
    """Report how a resolver result (``name -> version``) departs from ``locked``."""
    target = {normalize_name(name): LockedPin(normalize_name(name), str(v)) for name, v in resolved.items()}
    return diff_lockfiles(locked, target)


def render_json(report: DriftReport) -> str:
    """Render ``report`` as stable, indented JSON with a trailing newline."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _cell(value: str | None) -> str:
    return "-" if value is None else value.replace("|", "\\|")


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary and table."""
    lines = ["# Lockfile drift report", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
    else:
        counts = report.counts()
        summary = ", ".join(f"{counts[kind]} {kind}" for kind in DRIFT_KINDS if counts[kind])
        lines.append(f"Drift detected: {summary}.")
        lines += ["", "| Package | Change | Baseline | Current |", "| --- | --- | --- | --- |"]
        for entry in report.entries:
            lines.append(
                f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.baseline_version)} "
                f"| {_cell(entry.current_version)} |"
            )
        mismatches = report.by_kind("hash-mismatch")
        if mismatches:
            lines += ["", "## Hash mismatches", ""]
            for entry in mismatches:
                lines.append(f"- `{entry.name}`")
                lines += [f"  - added `{digest}`" for digest in entry.added_hashes]
                lines += [f"  - removed `{digest}`" for digest in entry.removed_hashes]
    lines += ["", f"Unchanged packages: {len(report.unchanged)}"]
    return "\n".join(lines) + "\n"
