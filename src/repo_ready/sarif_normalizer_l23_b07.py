"""Strict SARIF 2.1.0 parser and finding normalizer.

``parse_sarif`` turns one SARIF log (JSON text, bytes or an already decoded
mapping) into a sorted tuple of ``Finding`` objects.  Parsing fails closed:
any structural problem, unsupported version or missing required run/result
field raises ``SarifError`` instead of silently dropping data, so a broken
upload can never make a CI gate pass.

Every finding carries a content fingerprint derived only from its rule id,
normalized location and whitespace-collapsed message.  The tool name is
deliberately excluded so the same issue reported by several tools (or by the
same tool in several runs) shares one fingerprint and can be deduplicated and
baselined independently of which scanner found it.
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
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int
    tools: tuple[str, ...]


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> tuple[Finding, ...]:
    """Parse a SARIF 2.1.0 log into findings sorted by location and rule.

    Raises ``SarifError`` on invalid JSON, a non-object document, a version
    other than 2.1.0, a missing or empty ``runs`` array, a run without
    ``tool.driver.name`` or ``results``, or a result without a rule id or
    message text, or with an unknown level or malformed location.
    """
    log = _load(source)
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log must contain a non-empty 'runs' array")

    findings = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return tuple(sorted(findings, key=sort_key))


def fingerprint(rule_id: str, uri: str, start_line: int, message: str) -> str:
    """Return a stable sha256 content fingerprint for a finding."""
    payload = json.dumps([rule_id, normalize_uri(uri), start_line, _collapse(message)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_uri(uri: str) -> str:
    """Use forward slashes and drop a leading ``./`` so equal paths compare equal."""
    uri = uri.strip().replace("\\", "/")
    while uri.startswith("./"):
        uri = uri[2:]
    return uri


def sort_key(finding: Finding) -> tuple[str, int, str, str]:
    """Deterministic ordering: location, then rule, then fingerprint."""
    return (finding.uri, finding.start_line, finding.rule_id, finding.fingerprint)


def _load(source: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from exc
    if not isinstance(source, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return source


def _parse_run(run: Any, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    driver = _mapping(_mapping(run.get("tool"), f"{where}.tool").get("driver"), f"{where}.tool.driver")
    tool = _text(driver.get("name"), f"{where}.tool.driver.name")
    rule_levels = _rule_levels(driver.get("rules", []), f"{where}.tool.driver.rules")

    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, tool, rule_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _rule_levels(rules: Any, where: str) -> dict[str, str]:
    if not isinstance(rules, list):
        raise SarifError(f"{where} must be an array")
    levels = {}
    for index, rule in enumerate(rules):
        rule = _mapping(rule, f"{where}[{index}]")
        rule_id = _text(rule.get("id"), f"{where}[{index}].id")
        config = rule.get("defaultConfiguration", {})
        level = _mapping(config, f"{where}[{index}].defaultConfiguration").get("level")
        if level is not None:
            levels[rule_id] = _level(level, f"{where}[{index}].defaultConfiguration.level")
    return levels


def _parse_result(result: Any, tool: str, rule_levels: Mapping[str, str], where: str) -> Finding:
    result = _mapping(result, where)
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _text(rule_id, f"{where}.ruleId")
    message = _collapse(_text(_mapping(result.get("message"), f"{where}.message").get("text"), f"{where}.message.text"))

    level = result.get("level")
    level = _level(level, f"{where}.level") if level is not None else rule_levels.get(rule_id, DEFAULT_LEVEL)

    uri, start_line = _location(result.get("locations", []), f"{where}.locations")
    return Finding(
        fingerprint=fingerprint(rule_id, uri, start_line, message),
        rule_id=rule_id,
        level=level,
        message=message,
        uri=uri,
        start_line=start_line,
        tools=(tool,),
    )


def _location(locations: Any, where: str) -> tuple[str, int]:
    """Return the primary (first) location's URI and start line, or ``("", 0)``."""
    if not isinstance(locations, list):
        raise SarifError(f"{where} must be an array")
    if not locations:
        return "", 0
    physical = _mapping(locations[0], f"{where}[0]").get("physicalLocation")
    if physical is None:
        return "", 0
    physical = _mapping(physical, f"{where}[0].physicalLocation")
    artifact = _mapping(physical.get("artifactLocation"), f"{where}[0].physicalLocation.artifactLocation")
    uri = normalize_uri(_text(artifact.get("uri"), f"{where}[0].physicalLocation.artifactLocation.uri"))
    region = physical.get("region")
    if region is None:
        return uri, 0
    start_line = _mapping(region, f"{where}[0].physicalLocation.region").get("startLine", 0)
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 0:
        raise SarifError(f"{where}[0].physicalLocation.region.startLine must be a non-negative integer")
    return uri, start_line


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value.strip()


def _level(value: Any, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}")
    return value


def _collapse(text: str) -> str:
    return " ".join(text.split())
