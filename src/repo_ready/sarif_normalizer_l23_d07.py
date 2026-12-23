"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

Each result becomes a :class:`NormalizedFinding` carrying the reporting tool,
rule identifier, level, message, primary location, and a SHA-256 content
fingerprint.  The fingerprint covers the rule identifier, the normalized
artifact URI, the start line, and the whitespace-collapsed message.  The tool
name is deliberately excluded so the same issue reported by several tools
collapses to one fingerprint during deduplication.

Parsing fails closed: any structural problem (wrong version, missing ``runs``,
missing tool driver name, result without a rule identifier or message text,
unknown level) raises :class:`SarifError` instead of silently dropping data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
# SARIF 2.1.0 section 3.27.10: a result without ``level`` defaults to warning.
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class NormalizedFinding:
    fingerprint: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int
    tools: tuple[str, ...]


def fingerprint(rule_id: str, uri: str, start_line: int, message: str) -> str:
    """Return the SHA-256 hex content fingerprint for a finding."""
    canonical = json.dumps(
        {
            "line": start_line,
            "message": " ".join(message.split()),
            "rule": rule_id,
            "uri": normalize_uri(uri),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_uri(uri: str) -> str:
    """Return ``uri`` with backslashes, ``file://`` and leading ``./`` removed."""
    uri = uri.replace("\\", "/")
    if uri.startswith("file://"):
        uri = uri[len("file://") :]
    while uri.startswith("./"):
        uri = uri[2:]
    return uri


def load_sarif(text: str) -> list[NormalizedFinding]:
    """Parse SARIF JSON text and return its normalized findings."""
    try:
        log = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SarifError(f"invalid JSON: {exc.msg}") from None
    return normalize_log(log)


def normalize_log(log: object) -> list[NormalizedFinding]:
    """Return normalized findings for a decoded SARIF log, in document order."""
    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"SARIF version must be {SARIF_VERSION!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must have a 'runs' array")

    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _require_text(_get_path(run, ("tool", "driver", "name")), f"{where}.tool.driver.name")
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be an array")
        for result_index, result in enumerate(results):
            findings.append(_normalize_result(result, tool, f"{where}.results[{result_index}]"))
    return findings


def _normalize_result(result: object, tool: str, where: str) -> NormalizedFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None:
        rule_id = _get_path(result, ("rule", "id"))
    rule_id = _require_text(rule_id, f"{where}.ruleId")

    message = _require_text(_get_path(result, ("message", "text")), f"{where}.message.text")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    uri, start_line = _primary_location(result.get("locations"), where)
    return NormalizedFinding(
        fingerprint=fingerprint(rule_id, uri, start_line, message),
        rule_id=rule_id,
        level=level,
        message=message,
        uri=normalize_uri(uri),
        start_line=start_line,
        tools=(tool,),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int]:
    if locations is None or locations == []:
        return "", 0
    if not isinstance(locations, list) or not isinstance(locations[0], Mapping):
        raise SarifError(f"{where}.locations must be an array of objects")
    physical = locations[0].get("physicalLocation")
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")

    uri = _get_path(physical, ("artifactLocation", "uri"))
    if uri is None:
        uri = ""
    elif not isinstance(uri, str):
        raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation.uri must be a string")

    start_line = _get_path(physical, ("region", "startLine"))
    if start_line is None:
        start_line = 0
    elif isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{where}.locations[0].physicalLocation.region.startLine must be a positive integer")
    return uri, start_line


def _get_path(node: object, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{field} is required and must be a non-empty string")
    return value
