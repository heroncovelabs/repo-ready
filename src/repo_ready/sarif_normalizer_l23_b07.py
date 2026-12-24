"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

Pure standard library.  :func:`parse_sarif` takes SARIF JSON text (or an
already-decoded mapping) and returns a tuple of :class:`NormalizedFinding`
objects, one per ``run.results`` entry, sorted deterministically.

Each finding carries a content fingerprint (SHA-256 over the tool name, rule
id, level, message and primary location) that does not depend on the order of
runs or results, so the same defect reported twice yields the same fingerprint.

Malformed input fails closed: :class:`SarifError` is raised for invalid JSON,
a wrong ``version``, a missing or empty ``runs`` list, a run without a tool
driver name, or a result without a ``ruleId`` and a message text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "LEVELS",
    "NormalizedFinding",
    "SarifError",
    "parse_sarif",
    "fingerprint",
]

SARIF_VERSION = "2.1.0"
#: Accepted SARIF result levels, most severe first.
LEVELS: tuple[str, ...] = ("error", "warning", "note", "none")
_LEVEL_RANK = {level: index for index, level in enumerate(LEVELS)}
_DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF log is malformed and cannot be trusted."""


@dataclass(frozen=True)
class NormalizedFinding:
    """One SARIF result after normalization.

    ``path`` is the primary artifact URI (empty when absent), ``line`` is the
    1-based start line (``0`` when absent) and ``fingerprint`` is the stable
    content hash used for de-duplication and baseline matching.
    """

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fingerprint(tool: str, rule_id: str, level: str, message: str, path: str, line: int) -> str:
    """Return the stable SHA-256 hex fingerprint of a finding's content.

    Fields are joined with NUL separators so distinct field splits cannot
    collide.  The line number is part of the content.
    """
    parts = (tool, rule_id, level, message, path, str(line))
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> tuple[NormalizedFinding, ...]:
    """Parse a SARIF 2.1.0 log and return its normalized findings.

    ``source`` may be JSON text/bytes or an already-decoded mapping.  Results
    are returned sorted by (path, line, rule_id, level, message, fingerprint),
    so input order never changes the output.

    Raises:
        TypeError: When ``source`` is not text, bytes or a mapping.
        SarifError: When the log is not valid SARIF 2.1.0 for the fields used.
    """
    if isinstance(source, (str, bytes)):
        try:
            log = json.loads(source)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    elif isinstance(source, Mapping):
        log = source
    else:
        raise TypeError(f"source must be str, bytes or a mapping, got {type(source).__name__}")

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log must contain a non-empty 'runs' list")

    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, run_index))
    return tuple(
        sorted(
            findings,
            key=lambda f: (f.path, f.line, f.rule_id, _LEVEL_RANK[f.level], f.message, f.fingerprint),
        )
    )


def _parse_run(run: Any, run_index: int) -> list[NormalizedFinding]:
    """Return the normalized findings of one run, failing closed on bad fields."""
    field = f"runs[{run_index}]"
    if not isinstance(run, Mapping):
        raise SarifError(f"{field} must be an object")
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    if not isinstance(driver, Mapping):
        raise SarifError(f"{field}.tool.driver must be an object")
    tool_name = _non_empty(driver.get("name"), f"{field}.tool.driver.name")

    results = run.get("results", [])
    if not isinstance(results, list):
        raise SarifError(f"{field}.results must be a list")
    return [
        _parse_result(tool_name, result, f"{field}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(tool: str, result: Any, field: str) -> NormalizedFinding:
    """Normalize one SARIF result object."""
    if not isinstance(result, Mapping):
        raise SarifError(f"{field} must be an object")
    rule_id = _non_empty(result.get("ruleId"), f"{field}.ruleId")
    message_obj = result.get("message")
    if not isinstance(message_obj, Mapping):
        raise SarifError(f"{field}.message must be an object")
    message = _non_empty(message_obj.get("text"), f"{field}.message.text")

    level = result.get("level", _DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{field}.level must be one of {', '.join(LEVELS)}, got {level!r}")

    path, line = _primary_location(result.get("locations"), f"{field}.locations")
    return NormalizedFinding(
        tool=tool,
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        line=line,
        fingerprint=fingerprint(tool, rule_id, level, message, path, line),
    )


def _primary_location(raw: Any, field: str) -> tuple[str, int]:
    """Return ``(uri, startLine)`` of the first physical location, or ``("", 0)``."""
    if raw is None:
        return "", 0
    if not isinstance(raw, list):
        raise SarifError(f"{field} must be a list")
    if not raw:
        return "", 0
    location = raw[0]
    if not isinstance(location, Mapping):
        raise SarifError(f"{field}[0] must be an object")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{field}[0].physicalLocation must be an object")
    artifact = physical.get("artifactLocation")
    uri = ""
    if isinstance(artifact, Mapping) and artifact.get("uri") is not None:
        if not isinstance(artifact.get("uri"), str):
            raise SarifError(f"{field}[0].physicalLocation.artifactLocation.uri must be a string")
        uri = artifact["uri"].strip()
    region = physical.get("region")
    line = 0
    if isinstance(region, Mapping) and region.get("startLine") is not None:
        start = region["startLine"]
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise SarifError(f"{field}[0].physicalLocation.region.startLine must be a positive integer")
        line = start
    return uri, line


def _non_empty(value: Any, field: str) -> str:
    """Return ``value`` stripped, raising :class:`SarifError` if missing or blank."""
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{field} must be a non-empty string")
    return value.strip()
