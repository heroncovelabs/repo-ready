"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts SARIF JSON text (or an already decoded mapping) and
validates the structure this package relies on.  ``normalize_sarif`` turns
every result of every run into a :class:`Finding` carrying a stable content
fingerprint.

Parsing fails closed: any structural problem (wrong version, missing
``runs``, a run without ``tool.driver.name`` or ``results``, a result without
a rule identifier or ``message.text``, an unknown level, ...) raises
:class:`SarifError` instead of silently dropping data, so a broken scanner
upload can never make a CI gate pass.

The fingerprint covers the rule identifier, the normalized artifact URI, the
start line and the whitespace-collapsed message.  The tool name is excluded
on purpose so identical findings reported by several tools share one
fingerprint and can be deduplicated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
# Most severe first.
LEVELS = ("error", "warning", "note", "none")
# SARIF 2.1.0 section 3.27.10: a result without a level defaults to "warning".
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
    start_line: int | None
    tools: tuple[str, ...]


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Decode ``source`` and validate its top-level SARIF 2.1.0 structure."""
    if isinstance(source, Mapping):
        doc: Any = dict(source)
    else:
        try:
            doc = json.loads(source)
        except (TypeError, ValueError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise SarifError("SARIF log must be a JSON object")
    if doc.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = doc.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")
    return doc


def normalize_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Return the findings of every run in ``source``, sorted deterministically."""
    doc = parse_sarif(source)
    findings: list[Finding] = []
    for run_index, run in enumerate(doc["runs"]):
        findings.extend(_normalize_run(run, f"runs[{run_index}]"))
    return sorted(findings, key=finding_sort_key)


def fingerprint(rule_id: str, uri: str, start_line: int | None, message: str) -> str:
    """Return the SHA-256 hex content fingerprint of a finding."""
    canonical = json.dumps(
        {
            "rule": rule_id,
            "uri": normalize_uri(uri),
            "line": start_line,
            "message": " ".join(message.split()),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_uri(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash relative path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def finding_sort_key(finding: Finding) -> tuple[Any, ...]:
    """Sort by severity, then location, rule and fingerprint."""
    return (
        LEVELS.index(finding.level),
        finding.uri,
        finding.start_line or 0,
        finding.rule_id,
        finding.fingerprint,
    )


def _normalize_run(run: Any, where: str) -> list[Finding]:
    if not isinstance(run, dict):
        raise SarifError(f"{where} must be an object")
    driver = _require_mapping(_require_mapping(run, "tool", where), "driver", f"{where}.tool")
    tool = _require_text(driver, "name", f"{where}.tool.driver")
    rule_levels = _rule_levels(driver, f"{where}.tool.driver")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where} must contain a 'results' array")
    return [
        _normalize_result(result, tool, rule_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _rule_levels(driver: dict[str, Any], where: str) -> dict[str, str]:
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.rules must be an array")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        rule_where = f"{where}.rules[{index}]"
        if not isinstance(rule, dict):
            raise SarifError(f"{rule_where} must be an object")
        rule_id = _require_text(rule, "id", rule_where)
        config = rule.get("defaultConfiguration", {})
        if not isinstance(config, dict):
            raise SarifError(f"{rule_where}.defaultConfiguration must be an object")
        if "level" in config:
            levels[rule_id] = _check_level(config["level"], f"{rule_where}.defaultConfiguration")
    return levels


def _normalize_result(
    result: Any, tool: str, rule_levels: dict[str, str], where: str
) -> Finding:
    if not isinstance(result, dict):
        raise SarifError(f"{where} must be an object")
    rule_id = _result_rule_id(result, where)
    message = _require_text(_require_mapping(result, "message", where), "text", f"{where}.message")
    if "level" in result:
        level = _check_level(result["level"], where)
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)
    uri, start_line = _primary_location(result, where)
    return Finding(
        fingerprint=fingerprint(rule_id, uri, start_line, message),
        rule_id=rule_id,
        level=level,
        message=" ".join(message.split()),
        uri=normalize_uri(uri),
        start_line=start_line,
        tools=(tool,),
    )


def _result_rule_id(result: dict[str, Any], where: str) -> str:
    if "ruleId" in result:
        return _require_text(result, "ruleId", where)
    rule = result.get("rule")
    if isinstance(rule, dict) and "id" in rule:
        return _require_text(rule, "id", f"{where}.rule")
    raise SarifError(f"{where} is missing 'ruleId'")


def _primary_location(result: dict[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", None
    location = locations[0]
    loc_where = f"{where}.locations[0]"
    if not isinstance(location, dict):
        raise SarifError(f"{loc_where} must be an object")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None
    if not isinstance(physical, dict):
        raise SarifError(f"{loc_where}.physicalLocation must be an object")
    phys_where = f"{loc_where}.physicalLocation"
    artifact = _require_mapping(physical, "artifactLocation", phys_where)
    uri = _require_text(artifact, "uri", f"{phys_where}.artifactLocation")
    region = physical.get("region")
    if region is None:
        return uri, None
    if not isinstance(region, dict):
        raise SarifError(f"{phys_where}.region must be an object")
    start_line = region.get("startLine")
    if start_line is None:
        return uri, None
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{phys_where}.region.startLine must be a positive integer")
    return uri, start_line


def _check_level(value: Any, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    return value


def _require_mapping(container: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    value = container.get(key)
    if not isinstance(value, dict):
        raise SarifError(f"{where} is missing object '{key}'")
    return value


def _require_text(container: dict[str, Any], key: str, where: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} is missing non-empty string '{key}'")
    return value
