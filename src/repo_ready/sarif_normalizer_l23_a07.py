"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

Only the subset of SARIF needed for triage is read: each run's tool driver
name and rules, and each result's rule identifier, level, message and first
physical location.  Parsing fails closed: anything structurally invalid, or a
missing required run/result field, raises :class:`SarifError` instead of
silently dropping findings, so a broken report can never make a CI gate pass.

The content fingerprint is a SHA-256 over the rule identifier, the normalized
artifact URI, the region (snippet text when present, otherwise the start line)
and the whitespace-collapsed message.  The tool name is deliberately excluded
so the same issue reported by several tools deduplicates to one finding.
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
    """Raised when a SARIF document is invalid or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """A single normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int | None
    fingerprint: str


def normalize_uri(uri: str) -> str:
    """Return ``uri`` with forward slashes and without a leading ``./``."""
    normalized = uri.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def fingerprint(rule_id: str, uri: str, region: str, message: str) -> str:
    """Return a stable SHA-256 hex digest identifying a finding's content."""
    parts = (rule_id, normalize_uri(uri), region, " ".join(message.split()))
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_sarif(text: str) -> list[Finding]:
    """Parse SARIF JSON text and return its normalized findings."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SarifError(f"SARIF is not valid JSON: {exc.msg}") from None
    return parse_sarif(document)


def parse_sarif(document: Any) -> list[Finding]:
    """Return normalized findings from a decoded SARIF 2.1.0 document."""
    log = _require_mapping(document, "SARIF log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"SARIF log version must be {SARIF_VERSION!r}")
    runs = _require_list(log.get("runs"), "runs")
    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def _parse_run(run: Any, where: str) -> list[Finding]:
    run = _require_mapping(run, where)
    tool = _require_mapping(run.get("tool"), f"{where}.tool")
    driver = _require_mapping(tool.get("driver"), f"{where}.tool.driver")
    tool_name = _require_text(driver.get("name"), f"{where}.tool.driver.name")
    default_levels = _rule_default_levels(driver.get("rules", []), f"{where}.tool.driver.rules")
    results = _require_list(run.get("results"), f"{where}.results")
    return [
        _parse_result(result, f"{where}.results[{index}]", tool_name, default_levels)
        for index, result in enumerate(results)
    ]


def _rule_default_levels(rules: Any, where: str) -> dict[str, str]:
    levels: dict[str, str] = {}
    for index, rule in enumerate(_require_list(rules, where)):
        rule = _require_mapping(rule, f"{where}[{index}]")
        rule_id = _require_text(rule.get("id"), f"{where}[{index}].id")
        config = rule.get("defaultConfiguration")
        if config is None:
            continue
        config = _require_mapping(config, f"{where}[{index}].defaultConfiguration")
        if "level" in config:
            levels[rule_id] = _require_level(config["level"], f"{where}[{index}].defaultConfiguration.level")
    return levels


def _parse_result(result: Any, where: str, tool_name: str, default_levels: Mapping[str, str]) -> Finding:
    result = _require_mapping(result, where)
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _require_text(rule_id, f"{where}.ruleId")
    if "level" in result:
        level = _require_level(result["level"], f"{where}.level")
    else:
        level = default_levels.get(rule_id, DEFAULT_LEVEL)
    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _require_text(message.get("text"), f"{where}.message.text")
    uri, start_line, snippet = _first_location(result.get("locations", []), f"{where}.locations")
    region = snippet if snippet is not None else ("" if start_line is None else str(start_line))
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        uri=uri,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, uri, region, text),
    )


def _first_location(locations: Any, where: str) -> tuple[str, int | None, str | None]:
    locations = _require_list(locations, where)
    if not locations:
        return "", None, None
    location = _require_mapping(locations[0], f"{where}[0]")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None, None
    physical = _require_mapping(physical, f"{where}[0].physicalLocation")
    artifact = _require_mapping(physical.get("artifactLocation"), f"{where}[0].physicalLocation.artifactLocation")
    uri = normalize_uri(_require_text(artifact.get("uri"), f"{where}[0].physicalLocation.artifactLocation.uri"))
    region = physical.get("region")
    if region is None:
        return uri, None, None
    region = _require_mapping(region, f"{where}[0].physicalLocation.region")
    start_line = region.get("startLine")
    if start_line is not None and (type(start_line) is not int or start_line < 1):
        raise SarifError(f"{where}[0].physicalLocation.region.startLine must be a positive integer")
    snippet = region.get("snippet")
    snippet_text = None
    if snippet is not None:
        snippet = _require_mapping(snippet, f"{where}[0].physicalLocation.region.snippet")
        snippet_text = _require_text(snippet.get("text"), f"{where}[0].physicalLocation.region.snippet.text")
        snippet_text = " ".join(snippet_text.split())
    return uri, start_line, snippet_text


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be an array")
    return value


def _require_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value


def _require_level(value: Any, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}")
    return value
