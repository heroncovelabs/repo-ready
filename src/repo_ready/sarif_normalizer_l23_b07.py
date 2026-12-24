"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

Pure standard library.  :func:`parse_sarif` takes a SARIF log as JSON text
(``str``/``bytes``) or an already-decoded mapping and returns a tuple of
:class:`NormalizedFinding` objects, one per ``result`` of every ``run``.

Fail closed: invalid JSON, a missing or wrong ``version``, a missing ``runs``
list, or a result without a usable ``ruleId`` / ``message.text`` raises
:class:`SarifError`.  Nothing is silently skipped.

The content fingerprint is a SHA-256 over the rule id, message and the sorted
(uri, start line) locations.  It does not depend on the tool name, the
severity level, the tool version, the run order or absolute host paths, so
the same defect reported by several tools gets the same fingerprint and can
be merged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LEVELS",
    "NormalizedFinding",
    "SarifError",
    "fingerprint_of",
    "parse_sarif",
]

SARIF_VERSION = "2.1.0"
#: Allowed SARIF result levels; a missing level defaults to ``warning``.
LEVELS: tuple[str, ...] = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed."""


@dataclass(frozen=True)
class NormalizedFinding:
    """One SARIF result in normalized form.

    ``locations`` is a sorted tuple of ``(uri, start_line)`` pairs; ``start_line``
    is ``0`` when the result has no region.  ``fingerprint`` is the stable
    SHA-256 hex digest described in the module docstring.
    """

    tool: str
    rule_id: str
    level: str
    message: str
    locations: tuple[tuple[str, int], ...]
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "locations": [{"uri": uri, "start_line": line} for uri, line in self.locations],
            "fingerprint": self.fingerprint,
        }


def fingerprint_of(
    rule_id: str,
    message: str,
    locations: tuple[tuple[str, int], ...],
) -> str:
    """Return the stable SHA-256 hex fingerprint of a finding's content.

    The tool name and the severity level are deliberately excluded so that
    the same defect reported by several tools, possibly at different
    severities, gets one fingerprint and can be de-duplicated.
    """
    parts = [rule_id, message]
    parts.extend(f"{uri}\0{line}" for uri, line in sorted(locations))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> tuple[NormalizedFinding, ...]:
    """Parse a SARIF 2.1.0 log and return its normalized findings.

    Findings keep log order: runs in order, results in order.

    Raises:
        SarifError: On invalid JSON, wrong version, missing ``runs``/``results``,
            or a result without a non-empty ``ruleId`` or ``message.text``.
        TypeError: When ``source`` is not text, bytes or a mapping.
    """
    log = _decode(source)
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"version must be {SARIF_VERSION!r}, got {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("runs must be a non-empty list")
    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, run_index))
    return tuple(findings)


def _decode(source: object) -> dict[str, Any]:
    """Return the top-level SARIF object as a dict, decoding JSON when needed."""
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError(f"SARIF bytes are not UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from exc
    if not isinstance(source, Mapping):
        raise TypeError(f"source must be text, bytes or a mapping, got {type(source).__name__}")
    return dict(source)


def _parse_run(run: object, run_index: int) -> list[NormalizedFinding]:
    """Return the normalized findings of one run."""
    field = f"runs[{run_index}]"
    if not isinstance(run, dict):
        raise SarifError(f"{field} must be an object")
    tool = _driver_name(run, field)
    results = run.get("results", [])
    if not isinstance(results, list):
        raise SarifError(f"{field}.results must be a list")
    return [_parse_result(result, tool, f"{field}.results[{i}]") for i, result in enumerate(results)]


def _driver_name(run: dict[str, Any], field: str) -> str:
    """Return ``tool.driver.name`` of a run, failing closed when absent."""
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, dict) else None
    name = driver.get("name") if isinstance(driver, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{field}.tool.driver.name must be a non-empty string")
    return name.strip()


def _parse_result(result: object, tool: str, field: str) -> NormalizedFinding:
    """Normalize one SARIF result object."""
    if not isinstance(result, dict):
        raise SarifError(f"{field} must be an object")
    rule_id = result.get("ruleId")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{field}.ruleId must be a non-empty string")
    message = result.get("message")
    text = message.get("text") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{field}.message.text must be a non-empty string")
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{field}.level must be one of {', '.join(LEVELS)}")
    locations = tuple(sorted(_parse_locations(result.get("locations"), field)))
    rule = rule_id.strip()
    body = text.strip()
    return NormalizedFinding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=body,
        locations=locations,
        fingerprint=fingerprint_of(rule, body, locations),
    )


def _parse_locations(raw: object, field: str) -> list[tuple[str, int]]:
    """Return ``(uri, start_line)`` pairs from a result's ``locations`` list."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SarifError(f"{field}.locations must be a list")
    pairs: list[tuple[str, int]] = []
    for index, location in enumerate(raw):
        loc_field = f"{field}.locations[{index}]"
        physical = location.get("physicalLocation") if isinstance(location, dict) else None
        if not isinstance(physical, dict):
            raise SarifError(f"{loc_field}.physicalLocation must be an object")
        artifact = physical.get("artifactLocation")
        uri = artifact.get("uri") if isinstance(artifact, dict) else None
        if not isinstance(uri, str) or not uri.strip():
            raise SarifError(f"{loc_field}.artifactLocation.uri must be a non-empty string")
        region = physical.get("region")
        line = region.get("startLine", 0) if isinstance(region, dict) else 0
        if isinstance(line, bool) or not isinstance(line, int) or line < 0:
            raise SarifError(f"{loc_field}.region.startLine must be a non-negative integer")
        pairs.append((uri.strip(), line))
    return pairs
