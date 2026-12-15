"""Bounded verification-contract emission.

A contract is a flat, sorted ``dict[str, str]`` derived only from static
detection, discovery, lock and scan results. It is emitted only when exactly
one test command was discovered and nothing blocks it; otherwise no command is
guessed and an explicit finding explains why. Contracts never contain host
paths, timestamps, random IDs or environment values.
"""

from __future__ import annotations

from collections.abc import Iterable

from .detect import CARGO_TOML, GO_MOD, PYPROJECT, Detection
from .discover import Discovery
from .locks import LOCK_MISSING, MANIFEST_INVALID
from .models import FAIL, PASS, SCHEMA_VERSION, WARN, Finding

EMITTED = "contract.emitted"
UNAVAILABLE = "contract.unavailable"
BLOCKED = "contract.blocked"

NETWORK_MODE = "none"
_BLOCKING_IDS = frozenset({LOCK_MISSING, MANIFEST_INVALID})


def emit_contract(
    detection: Detection,
    discovery: Discovery,
    lock_findings: Iterable[Finding],
    scan_findings: Iterable[Finding],
    repeat_runs: int | None = None,
) -> tuple[dict[str, str] | None, tuple[Finding, ...]]:
    """Return ``(contract, findings)``; ``contract`` is ``None`` when refused."""
    commands = discovery.commands
    if len(commands) != 1:
        reason = (
            "no test command was discovered"
            if not commands
            else "multiple competing test commands were discovered: "
            + "; ".join(c.command for c in commands)
        )
        evidence = tuple(path for c in commands for path in c.evidence)
        message = f"verification contract not emitted: {reason}; no command is guessed"
        return None, (Finding(UNAVAILABLE, WARN, message, evidence),)

    blocking = sorted(
        (
            finding
            for finding in (*detection.findings, *lock_findings, *scan_findings)
            if finding.severity == FAIL or finding.id in _BLOCKING_IDS
        ),
        key=Finding.sort_key,
    )
    if blocking:
        ids = ", ".join(sorted({finding.id for finding in blocking}))
        evidence = tuple(path for finding in blocking for path in finding.evidence)
        message = f"verification contract not emitted: blocked by {ids}"
        return None, (Finding(BLOCKED, FAIL, message, evidence),)

    candidate = commands[0]
    lock_files = _lock_files(detection, candidate.ecosystem)
    contract = {
        "ecosystem": candidate.ecosystem,
        "lock_files": ",".join(lock_files) or "none",
        "network_mode": NETWORK_MODE,
        "repeat_runs": str(repeat_runs) if repeat_runs is not None else "none",
        "schema_version": SCHEMA_VERSION,
        "verify_command": candidate.command,
    }
    finding = Finding(
        EMITTED,
        PASS,
        f"verification contract emitted for '{candidate.command}'",
        (*candidate.evidence, *lock_files),
    )
    return dict(sorted(contract.items())), (finding,)


def _lock_files(detection: Detection, ecosystem: str) -> tuple[str, ...]:
    """Return the sorted root lock files backing ``ecosystem``."""
    if ecosystem == "python" and detection.python:
        paths = [path for path in detection.python.evidence if path != PYPROJECT]
    elif ecosystem == "node" and detection.package_manager:
        paths = list(detection.package_manager.evidence)
    elif ecosystem == "go" and detection.go:
        paths = [path for path in detection.go.evidence if path != GO_MOD]
    elif ecosystem == "rust" and detection.rust:
        paths = [path for path in detection.rust.evidence if path != CARGO_TOML]
    else:
        paths = []
    return tuple(sorted(paths))
