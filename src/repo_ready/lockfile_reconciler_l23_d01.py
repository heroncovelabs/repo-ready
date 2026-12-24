"""Deterministic requirements lockfile parser and drift reconciler.

Pure standard library (uses :mod:`repo_ready.semver_solver_l23_d01` for PEP
440-style version comparison). This module implements:

- ``Pin``: one parsed lockfile entry (package name, pinned version, sorted
  hash digests).
- ``parse_lockfile``: parses a ``requirements.lock``-style text into a
  mapping of package name to :class:`Pin`, rejecting malformed lines,
  duplicate packages and blank names/versions/hashes with a clear
  ``LockfileParseError``.
- ``compute_drift`` / ``reconcile_lockfiles``: compares a previous
  ("baseline") lockfile against a current ("candidate") lockfile and
  classifies every changed package as ``added``, ``removed``, ``upgraded``,
  ``downgraded`` or ``hash_mismatch``. Unchanged packages are omitted.
- ``render_markdown`` / ``render_json``: deterministic report rendering,
  always sorted by package name, suitable for CI comments or machine
  consumption.

Line format
-----------
One pin per logical line::

    name==1.2.3 --hash=sha256:<64 lowercase hex> --hash=sha256:<...>

Blank lines and lines starting with ``#`` are ignored. A backslash at the
end of a line continues the pin onto the next line (as in ``pip``'s
``--hash``-pinned lockfiles), so long hash lists can be wrapped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from repo_ready.semver_solver_l23_d01 import InvalidVersionError, Version

__all__ = [
    "Pin",
    "LockfileParseError",
    "parse_lockfile",
    "DriftEntry",
    "ADDED",
    "REMOVED",
    "UPGRADED",
    "DOWNGRADED",
    "HASH_MISMATCH",
    "compute_drift",
    "reconcile_lockfiles",
    "render_markdown",
    "render_json",
]

ADDED = "added"
REMOVED = "removed"
UPGRADED = "upgraded"
DOWNGRADED = "downgraded"
HASH_MISMATCH = "hash_mismatch"

_STATUS_ORDER = {ADDED: 0, REMOVED: 1, UPGRADED: 2, DOWNGRADED: 3, HASH_MISMATCH: 4}

_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PIN_RE = re.compile(r"^(?P<name>[^=\s]+)==(?P<version>[^\s]+)(?P<rest>.*)$")
_HASH_TOKEN_RE = re.compile(r"^--hash=(?P<digest>.+)$")


class LockfileParseError(ValueError):
    """Raised when a lockfile line cannot be parsed into a valid pin."""


@dataclass(frozen=True)
class Pin:
    """One resolved package pin: a name, an exact version, and its hash digests.

    ``hashes`` is stored sorted and de-duplicated so that two lockfiles
    listing the same digests in a different order compare as identical.
    """

    name: str
    version: str
    hashes: Tuple[str, ...]


def _logical_lines(text: str) -> List[Tuple[int, str]]:
    """Join backslash-continued lines, strip blank/comment lines, keep start line numbers."""
    lines: List[Tuple[int, str]] = []
    buffer: List[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if not buffer:
            start = lineno
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1].strip())
            continue
        buffer.append(stripped)
        lines.append((start, " ".join(part for part in buffer if part).strip()))
        buffer = []
    if buffer:
        lines.append((start, " ".join(part for part in buffer if part).strip()))
    return [(lineno, line) for lineno, line in lines if line]


def parse_lockfile(text: object) -> Dict[str, Pin]:
    """Parse a requirements-lock-style text into ``{name: Pin}``.

    Raises ``LockfileParseError`` when:

    - ``text`` is not a string;
    - a non-blank, non-comment logical line is not ``name==version`` (with
      optional trailing ``--hash=...`` tokens);
    - the package name or version is empty, or the name contains characters
      outside ``[A-Za-z0-9._-]`` (and must start/end alphanumeric);
    - a ``--hash=`` token has an empty digest;
    - the same package name is pinned more than once in the same file.

    An empty or whitespace/comment-only ``text`` parses to an empty mapping.
    """
    if not isinstance(text, str):
        raise LockfileParseError(f"lockfile text must be a string, got {text!r}")

    pins: Dict[str, Pin] = {}
    for lineno, line in _logical_lines(text):
        match = _PIN_RE.match(line)
        if match is None:
            raise LockfileParseError(f"line {lineno}: malformed pin {line!r}; expected 'name==version'")
        name = match.group("name")
        version = match.group("version")
        rest = match.group("rest").strip()
        if not _NAME_RE.match(name):
            raise LockfileParseError(f"line {lineno}: invalid package name {name!r}")
        if not version:
            raise LockfileParseError(f"line {lineno}: empty version for package {name!r}")
        hashes: List[str] = []
        if rest:
            for token in rest.split():
                hash_match = _HASH_TOKEN_RE.match(token)
                if hash_match is None:
                    raise LockfileParseError(f"line {lineno}: unexpected token {token!r} for package {name!r}")
                digest = hash_match.group("digest")
                if not digest:
                    raise LockfileParseError(f"line {lineno}: empty --hash= digest for package {name!r}")
                hashes.append(digest)
        if name in pins:
            raise LockfileParseError(f"line {lineno}: duplicate pin for package {name!r}")
        pins[name] = Pin(name=name, version=version, hashes=tuple(sorted(set(hashes))))
    return pins


class ReconciliationError(ValueError):
    """Raised when drift cannot be classified, e.g. an unparseable version."""


@dataclass(frozen=True)
class DriftEntry:
    """One package's classified change between a baseline and a candidate lockfile.

    ``status`` is one of ``added``, ``removed``, ``upgraded``,
    ``downgraded`` or ``hash_mismatch``. The side that does not apply
    (e.g. ``baseline_version`` for an ``added`` package) is ``None``.
    """

    name: str
    status: str
    baseline_version: str | None
    baseline_hashes: Tuple[str, ...]
    candidate_version: str | None
    candidate_hashes: Tuple[str, ...]


def _classify_changed(name: str, before: Pin, after: Pin) -> str:
    """Classify a package present on both sides as upgraded, downgraded or hash_mismatch.

    Version comparison uses PEP 440-style ordering via
    :class:`~repo_ready.semver_solver_l23_d01.Version`. Raises
    ``ReconciliationError`` when either side's version string cannot be
    parsed as a release version -- drift cannot be classified reliably
    otherwise.
    """
    try:
        before_version = Version.parse(before.version)
        after_version = Version.parse(after.version)
    except InvalidVersionError as exc:
        raise ReconciliationError(f"cannot compare versions for {name!r}: {exc}") from exc
    if after_version > before_version:
        return UPGRADED
    if after_version < before_version:
        return DOWNGRADED
    if before.hashes != after.hashes:
        return HASH_MISMATCH
    return ""  # unchanged


def compute_drift(baseline: Mapping[str, Pin], candidate: Mapping[str, Pin]) -> List[DriftEntry]:
    """Compare two parsed lockfiles and return the list of drifted packages.

    Packages present only in ``candidate`` are ``added``; present only in
    ``baseline`` are ``removed``; present in both with a higher candidate
    version are ``upgraded``; with a lower candidate version are
    ``downgraded``; with the same version but different hash digests are
    ``hash_mismatch``. Packages identical on both sides are omitted.
    Results are sorted by package name.
    """
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise ReconciliationError("baseline and candidate must be mappings of name to Pin")

    entries: List[DriftEntry] = []
    names = set(baseline) | set(candidate)
    for name in names:
        before = baseline.get(name)
        after = candidate.get(name)
        if before is None and after is not None:
            entries.append(
                DriftEntry(name, ADDED, None, (), after.version, after.hashes)
            )
        elif before is not None and after is None:
            entries.append(
                DriftEntry(name, REMOVED, before.version, before.hashes, None, ())
            )
        elif before is not None and after is not None:
            status = _classify_changed(name, before, after)
            if status:
                entries.append(
                    DriftEntry(name, status, before.version, before.hashes, after.version, after.hashes)
                )
    entries.sort(key=lambda entry: entry.name)
    return entries


def reconcile_lockfiles(baseline_text: object, candidate_text: object) -> List[DriftEntry]:
    """Parse two lockfile texts and return their classified drift entries.

    Equivalent to ``compute_drift(parse_lockfile(baseline_text),
    parse_lockfile(candidate_text))``; the same parse errors can be raised.
    """
    baseline = parse_lockfile(baseline_text)
    candidate = parse_lockfile(candidate_text)
    return compute_drift(baseline, candidate)


def _format_hashes(hashes: Tuple[str, ...]) -> str:
    return ", ".join(hashes) if hashes else "-"


def render_markdown(entries: List[DriftEntry]) -> str:
    """Render a deterministic Markdown table of drift entries, sorted by name.

    Columns: package, status, baseline version, candidate version, baseline
    hashes, candidate hashes. An empty ``entries`` list renders a table with
    only the header (and a note that there is no drift).
    """
    ordered = sorted(entries, key=lambda entry: (entry.name, _STATUS_ORDER[entry.status]))
    lines = [
        "| Package | Status | Baseline Version | Candidate Version | Baseline Hashes | Candidate Hashes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    if not ordered:
        lines.append("| _none_ | no drift | - | - | - | - |")
        return "\n".join(lines) + "\n"
    for entry in ordered:
        lines.append(
            "| {name} | {status} | {bv} | {cv} | {bh} | {ch} |".format(
                name=entry.name,
                status=entry.status,
                bv=entry.baseline_version or "-",
                cv=entry.candidate_version or "-",
                bh=_format_hashes(entry.baseline_hashes),
                ch=_format_hashes(entry.candidate_hashes),
            )
        )
    return "\n".join(lines) + "\n"


def render_json(entries: List[DriftEntry]) -> str:
    """Render drift entries as a deterministic, indented JSON array sorted by name.

    Each element is an object with keys ``name``, ``status``,
    ``baseline_version``, ``baseline_hashes``, ``candidate_version`` and
    ``candidate_hashes`` (hash lists are JSON arrays, sorted).
    """
    ordered = sorted(entries, key=lambda entry: (entry.name, _STATUS_ORDER[entry.status]))
    payload = [
        {
            "name": entry.name,
            "status": entry.status,
            "baseline_version": entry.baseline_version,
            "baseline_hashes": list(entry.baseline_hashes),
            "candidate_version": entry.candidate_version,
            "candidate_hashes": list(entry.candidate_hashes),
        }
        for entry in ordered
    ]
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
