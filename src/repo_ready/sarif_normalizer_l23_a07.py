"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

Only the subset of SARIF needed for triage is read: each run's tool driver
name and, for each result, its rule identifier, level, message text and first
physical location.  Parsing fails closed: any structural problem or missing
required run/result field raises :class:`SarifError` naming the offending
JSON path, rather than silently dropping findings.

A finding's fingerprint is a SHA-256 over the rule identifier, the normalized
artifact path, the start line and the whitespace-collapsed message.  The tool
name is deliberately excluded so the same issue reported by several tools (or
by several runs of one tool) collapses to one fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or missing required fields."""


@dataclass(frozen=True)
class Finding:
    """One SARIF result reduced to the fields used for triage."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    fingerprint: str


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Return the normalized findings of a SARIF 2.1.0 ``document``.

    ``document`` may be JSON text/bytes or an already-decoded mapping.
    Findings are returned in document order.  Raises :class:`SarifError` on
    invalid JSON, a wrong ``version``, or a missing/ill-typed required field.
    """
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError("document is not valid JSON") from exc
    log = _require_mapping(document, "$")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"$.version must be {SARIF_VERSION!r}")
    runs = _require_list(log.get("runs"), "$.runs")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        run_path = f"$.runs[{run_index}]"
        run = _require_mapping(run, run_path)
        tool = _require_mapping(run.get("tool"), f"{run_path}.tool")
        driver = _require_mapping(tool.get("driver"), f"{run_path}.tool.driver")
        tool_name = _require_text(driver.get("name"), f"{run_path}.tool.driver.name")
        results = _require_list(run.get("results"), f"{run_path}.results")
        for result_index, result in enumerate(results):
            findings.append(
                _normalize_result(result, tool_name, f"{run_path}.results[{result_index}]")
            )
    return findings


def fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return the stable SHA-256 hex content fingerprint for a finding."""
    canonical = json.dumps(
        {
            "line": start_line,
            "message": _collapse_whitespace(message),
            "path": normalize_path(path),
            "rule": rule_id,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Return ``uri`` as a forward-slash relative path without ``file://``/``./``."""
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    while path.startswith("./"):
        path = path[2:]
    return path


def _normalize_result(result: object, tool_name: str, where: str) -> Finding:
    result = _require_mapping(result, where)

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _require_text(rule_id, f"{where}.ruleId")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _collapse_whitespace(_require_text(message.get("text"), f"{where}.message.text"))

    path, start_line = _primary_location(result.get("locations"), where)
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, path, start_line, text),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int]:
    """Return ``(path, start_line)`` of the first location, or ``("", 0)``."""
    if locations is None:
        return "", 0
    locations = _require_list(locations, f"{where}.locations")
    if not locations:
        return "", 0
    location = _require_mapping(locations[0], f"{where}.locations[0]")
    physical_path = f"{where}.locations[0].physicalLocation"
    physical = _require_mapping(location.get("physicalLocation"), physical_path)
    artifact = _require_mapping(
        physical.get("artifactLocation"), f"{physical_path}.artifactLocation"
    )
    uri = _require_text(artifact.get("uri"), f"{physical_path}.artifactLocation.uri")
    start_line = 0
    region = physical.get("region")
    if region is not None:
        region = _require_mapping(region, f"{physical_path}.region")
        line = region.get("startLine", 0)
        if not isinstance(line, int) or isinstance(line, bool) or line < 0:
            raise SarifError(f"{physical_path}.region.startLine must be a non-negative integer")
        start_line = line
    return normalize_path(uri), start_line


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _require_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _require_list(value: object, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be an array")
    return value


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value
