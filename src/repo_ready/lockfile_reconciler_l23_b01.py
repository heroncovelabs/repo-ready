"""Parse pip ``requirements`` lockfiles and reconcile drift between two of them.

:func:`parse_lockfile` reads the ``name==version --hash=algo:digest`` format
written by ``pip-compile --generate-hashes`` (line continuations, comments,
extras, environment markers and pip option lines are understood).  Every
requirement must be an exact ``==``/``===`` pin.

:func:`detect_drift` compares a baseline lock with a candidate lock and
classifies each package as ``added``, ``removed``, ``upgraded``,
``downgraded`` or ``hash-mismatch`` (same version, different artifact
hashes).  Versions are compared with PEP 440 semantics from
:mod:`repo_ready.semver_solver_l23_b01`, so ``1.0`` and ``1.0.0`` are the
same pin.

:func:`render_markdown` and :func:`render_json` produce byte-for-byte
deterministic reports with entries sorted by normalised package name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from repo_ready.semver_solver_l23_b01 import InvalidVersion, normalize_name, parse_version

__all__ = [
    "ADDED",
    "DOWNGRADED",
    "DRIFT_KINDS",
    "DriftEntry",
    "DriftReport",
    "HASH_MISMATCH",
    "LockfileParseError",
    "Pin",
    "REMOVED",
    "UPGRADED",
    "detect_drift",
    "parse_lockfile",
    "reconcile_lockfiles",
    "render_json",
    "render_markdown",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash-mismatch"
DRIFT_KINDS = (ADDED, REMOVED, UPGRADED, DOWNGRADED, HASH_MISMATCH)

_REQ_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*"
    r"(?P<op>===|==)\s*(?P<version>[^\s;]+)\s*$"
)
_HASH_RE = re.compile(r"--hash[=\s]\s*(?P<algo>[A-Za-z0-9_]+):(?P<digest>[0-9A-Fa-f]+)")
_OPTION_PREFIXES = (
    "-r",
    "-c",
    "-e",
    "-i",
    "-f",
    "--requirement",
    "--constraint",
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "--trusted-host",
    "--no-binary",
    "--only-binary",
    "--prefer-binary",
    "--pre",
    "--no-index",
    "--require-hashes",
    "--use-feature",
)


class LockfileParseError(ValueError):
    """Raised for lines that are not exact pins; carries the 1-based line number."""

    def __init__(self, message: str, line: int) -> None:
        self.line = line
        super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class Pin:
    """One locked requirement."""

    name: str
    version: str
    hashes: frozenset[str] = frozenset()
    extras: tuple[str, ...] = ()
    marker: str | None = None
    line: int = 0


@dataclass(frozen=True)
class DriftEntry:
    """A single drifted package."""

    name: str
    kind: str
    old_version: str | None = None
    new_version: str | None = None
    missing_hashes: tuple[str, ...] = ()
    extra_hashes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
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
    """All drift between two lockfiles, sorted by package name."""

    entries: tuple[DriftEntry, ...] = ()
    unchanged: tuple[str, ...] = field(default=())

    @property
    def has_drift(self) -> bool:
        return bool(self.entries)

    def by_kind(self, kind: str) -> tuple[DriftEntry, ...]:
        return tuple(e for e in self.entries if e.kind == kind)

    def counts(self) -> dict[str, int]:
        return {kind: len(self.by_kind(kind)) for kind in DRIFT_KINDS}

    def as_dict(self) -> dict[str, object]:
        return {
            "has_drift": self.has_drift,
            "summary": self.counts(),
            "entries": [e.as_dict() for e in self.entries],
            "unchanged": list(self.unchanged),
        }


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw
        if not buffer:
            start = number
        # Strip comments: '#' at line start or preceded by whitespace.
        line = re.sub(r"(^|\s)#.*$", "", line)
        if line.rstrip().endswith("\\"):
            buffer.append(line.rstrip()[:-1])
            continue
        buffer.append(line)
        joined = " ".join(part.strip() for part in buffer).strip()
        buffer = []
        if joined:
            yield start, joined
    if buffer:
        joined = " ".join(part.strip() for part in buffer).strip()
        if joined:
            yield start, joined


def parse_lockfile(text: str) -> dict[str, Pin]:
    """Parse lockfile ``text`` into ``{normalised name: Pin}`` (sorted by name)."""
    pins: dict[str, Pin] = {}
    for number, line in _logical_lines(text):
        if line.startswith("-") and not line.startswith("--hash"):
            if line.startswith(_OPTION_PREFIXES):
                continue
            raise LockfileParseError(f"unsupported option: {line!r}", number)
        hashes = frozenset(
            f"{m['algo'].lower()}:{m['digest'].lower()}" for m in _HASH_RE.finditer(line)
        )
        body = _HASH_RE.sub("", line).strip()
        marker = None
        if ";" in body:
            body, marker_text = body.split(";", 1)
            marker = marker_text.strip() or None
            body = body.strip()
        match = _REQ_RE.match(body)
        if match is None:
            raise LockfileParseError(f"not an exact pin: {body!r}", number)
        version = match["version"]
        if match["op"] == "==":
            try:
                parse_version(version)
            except InvalidVersion as exc:
                raise LockfileParseError(f"invalid version {version!r}", number) from exc
        name = normalize_name(match["name"])
        if name in pins:
            raise LockfileParseError(
                f"duplicate pin for {name!r} (first on line {pins[name].line})", number
            )
        extras = tuple(
            sorted(normalize_name(e) for e in (match["extras"] or "").split(",") if e.strip())
        )
        pins[name] = Pin(name, version, hashes, extras, marker, number)
    return {name: pins[name] for name in sorted(pins)}


def _as_pins(lock: str | Mapping[str, Pin]) -> dict[str, Pin]:
    if isinstance(lock, str):
        return parse_lockfile(lock)
    return {normalize_name(name): pin for name, pin in lock.items()}


def _compare(old: str, new: str) -> int:
    try:
        a, b = parse_version(old), parse_version(new)
    except InvalidVersion:
        a_s, b_s = old.strip().lower(), new.strip().lower()
        return 0 if a_s == b_s else (-1 if a_s < b_s else 1)
    return 0 if a == b else (-1 if a < b else 1)


def detect_drift(
    baseline: str | Mapping[str, Pin], candidate: str | Mapping[str, Pin]
) -> DriftReport:
    """Classify every difference between ``baseline`` and ``candidate`` locks.

    A hash mismatch is reported when both sides pin the same version and both
    carry hashes but the hash sets differ.
    """
    old, new = _as_pins(baseline), _as_pins(candidate)
    entries: list[DriftEntry] = []
    unchanged: list[str] = []
    for name in sorted(set(old) | set(new)):
        before, after = old.get(name), new.get(name)
        if before is None:
            assert after is not None
            entries.append(DriftEntry(name, ADDED, None, after.version))
            continue
        if after is None:
            entries.append(DriftEntry(name, REMOVED, before.version, None))
            continue
        order = _compare(before.version, after.version)
        if order < 0:
            entries.append(DriftEntry(name, UPGRADED, before.version, after.version))
        elif order > 0:
            entries.append(DriftEntry(name, DOWNGRADED, before.version, after.version))
        elif before.hashes and after.hashes and before.hashes != after.hashes:
            entries.append(
                DriftEntry(
                    name,
                    HASH_MISMATCH,
                    before.version,
                    after.version,
                    missing_hashes=tuple(sorted(before.hashes - after.hashes)),
                    extra_hashes=tuple(sorted(after.hashes - before.hashes)),
                )
            )
        else:
            unchanged.append(name)
    return DriftReport(tuple(entries), tuple(unchanged))


def reconcile_lockfiles(baseline_text: str, candidate_text: str) -> DriftReport:
    """Parse two lockfile texts and return their :class:`DriftReport`."""
    return detect_drift(parse_lockfile(baseline_text), parse_lockfile(candidate_text))


def _cell(value: str | None) -> str:
    return "—" if value is None else value.replace("|", "\\|")


def render_markdown(report: DriftReport, title: str = "Lockfile drift report") -> str:
    """Render ``report`` as a deterministic Markdown document."""
    lines = [f"# {title}", ""]
    if not report.has_drift:
        lines.append("No drift detected.")
        return "\n".join(lines) + "\n"
    counts = report.counts()
    lines.append(
        "Summary: " + ", ".join(f"{counts[kind]} {kind}" for kind in DRIFT_KINDS if counts[kind])
    )
    lines += [
        "",
        "| Package | Change | Baseline | Candidate | Details |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in sorted(report.entries, key=lambda e: (e.name, e.kind)):
        details = []
        if entry.missing_hashes:
            details.append("missing " + ", ".join(f"`{h}`" for h in entry.missing_hashes))
        if entry.extra_hashes:
            details.append("unexpected " + ", ".join(f"`{h}`" for h in entry.extra_hashes))
        lines.append(
            f"| {_cell(entry.name)} | {entry.kind} | {_cell(entry.old_version)} | "
            f"{_cell(entry.new_version)} | {'; '.join(details) or '—'} |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: DriftReport) -> str:
    """Render ``report`` as deterministic, indented JSON with a trailing newline."""
    data = report.as_dict()
    data["entries"] = sorted(data["entries"], key=lambda e: (e["name"], e["kind"]))  # type: ignore[index]
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
