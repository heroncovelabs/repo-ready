"""SARIF 2.1.0 parsing and finding normalization.

``parse_sarif`` accepts a SARIF log as JSON text, bytes, or an already decoded
mapping and returns a sorted tuple of :class:`Finding` objects.  Parsing fails
closed: any structural problem (wrong version, missing ``runs``, a run without
``tool.driver.name`` or ``results``, a result without a rule identifier or
message text, an unknown ``level``) raises :class:`SarifError` instead of
silently dropping data.

Each finding carries a content fingerprint: a SHA-256 over the rule
identifier, normalized artifact path, start line and whitespace-collapsed
message.  The tool name is deliberately excluded so the same issue reported
by several tools shares one fingerprint and can be deduplicated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or missing required fields."""


@dataclass(frozen=True, order=True)
class Finding:
    """One normalized SARIF result."""

    path: str
    start_line: int
    rule_id: str
    level: str
    message: str
    tool: str
    fingerprint: str


def content_fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        [rule_id, path, start_line, " ".join(message.split())],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> tuple[Finding, ...]:
    """Parse a SARIF 2.1.0 log into sorted, normalized findings."""
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if document.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version (expected {SARIF_VERSION})")
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log is missing a 'runs' array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return tuple(sorted(findings))


def _parse_run(run: object, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = _require_mapping(run.get("tool"), f"{where}.tool")
    driver = _require_mapping(tool.get("driver"), f"{where}.tool.driver")
    tool_name = _require_text(driver.get("name"), f"{where}.tool.driver.name")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, tool_name, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(result: object, tool_name: str, where: str) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _require_text(rule_id, f"{where}.ruleId")

    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _require_text(message.get("text"), f"{where}.message.text")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    path, start_line = _parse_location(result.get("locations"), where)
    return Finding(
        path=path,
        start_line=start_line,
        rule_id=rule_id,
        level=level,
        message=text,
        tool=tool_name,
        fingerprint=content_fingerprint(rule_id, path, start_line, text),
    )


def _parse_location(locations: object, where: str) -> tuple[str, int]:
    """Return ``(path, start_line)`` from the first physical location, if any."""
    if locations is None:
        return "", 0
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", 0
    location = _require_mapping(locations[0], f"{where}.locations[0]")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", 0
    physical = _require_mapping(physical, f"{where}.locations[0].physicalLocation")
    artifact = _require_mapping(
        physical.get("artifactLocation"),
        f"{where}.locations[0].physicalLocation.artifactLocation",
    )
    uri = _require_text(
        artifact.get("uri"),
        f"{where}.locations[0].physicalLocation.artifactLocation.uri",
    )
    start_line = 0
    region = physical.get("region")
    if region is not None:
        region = _require_mapping(region, f"{where}.locations[0].physicalLocation.region")
        start_line = region.get("startLine", 0)
        if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 0:
            raise SarifError(
                f"{where}.locations[0].physicalLocation.region.startLine "
                "must be a non-negative integer"
            )
    return _normalize_uri(uri), start_line


def _normalize_uri(uri: str) -> str:
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    return str(PurePosixPath(path))


def _require_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} is required and must be an object")
    return value


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} is required and must be a non-empty string")
    return value
