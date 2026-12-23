"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF document (JSON text, bytes or an already
decoded mapping), validates the structure this triage engine relies on and
returns one :class:`Finding` per result.  Validation fails closed: any missing
or mistyped required run/result field raises :class:`SarifError` instead of
silently dropping the result, so a broken scanner upload can never make a CI
gate pass.

The content fingerprint is a SHA-256 over the rule id, the normalized
artifact path, the start line and the whitespace-collapsed message.  The tool
name is deliberately excluded so the same issue reported by several tools (or
by the same tool in several runs) shares one fingerprint and can be merged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
# SARIF 2.1.0 §3.27.10: a result without a level (and no rule default) is a warning.
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or misses required fields."""


@dataclass(frozen=True, order=True)
class Finding:
    """A single normalized result; ``tools`` lists every tool that reported it."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]


def fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return a stable SHA-256 hex digest identifying a finding's content."""
    payload = "\x1f".join((rule_id, path, str(start_line), " ".join(message.split())))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Validate a SARIF 2.1.0 document and return its findings, sorted."""
    log = _load(document)
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("'runs' must be a list")
    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return sorted(findings)


def _load(document: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    if not isinstance(document, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return document


def _parse_run(run: object, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    driver = _require_mapping(_require_mapping(run, "tool", where), "driver", f"{where}.tool")
    tool = _require_str(driver, "name", f"{where}.tool.driver")
    rule_levels = _rule_levels(driver, f"{where}.tool.driver")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be a list")
    return [
        _parse_result(result, tool, rule_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _rule_levels(driver: Mapping[str, Any], where: str) -> dict[str, str]:
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.rules must be a list")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        rule_where = f"{where}.rules[{index}]"
        if not isinstance(rule, Mapping):
            raise SarifError(f"{rule_where} must be an object")
        rule_id = _require_str(rule, "id", rule_where)
        config = rule.get("defaultConfiguration", {})
        if not isinstance(config, Mapping):
            raise SarifError(f"{rule_where}.defaultConfiguration must be an object")
        if "level" in config:
            levels[rule_id] = _check_level(config["level"], f"{rule_where}.defaultConfiguration")
    return levels


def _parse_result(result: object, tool: str, rule_levels: Mapping[str, str], where: str) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = _require_str(result, "ruleId", where)
    message = _require_str(_require_mapping(result, "message", where), "text", f"{where}.message")
    if "level" in result:
        level = _check_level(result["level"], where)
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)
    path, start_line = _location(result, where)
    return Finding(
        fingerprint=fingerprint(rule_id, path, start_line, message),
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        start_line=start_line,
        tools=(tool,),
    )


def _location(result: Mapping[str, Any], where: str) -> tuple[str, int]:
    """Return the first physical location as ``(path, start_line)``; ``("", 0)`` if absent."""
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
    if not locations:
        return "", 0
    loc_where = f"{where}.locations[0]"
    location = locations[0]
    if not isinstance(location, Mapping):
        raise SarifError(f"{loc_where} must be an object")
    physical = _require_mapping(location, "physicalLocation", loc_where)
    phys_where = f"{loc_where}.physicalLocation"
    artifact = _require_mapping(physical, "artifactLocation", phys_where)
    path = normalize_path(_require_str(artifact, "uri", f"{phys_where}.artifactLocation"))
    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{phys_where}.region must be an object")
    start_line = region.get("startLine", 0)
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 0:
        raise SarifError(f"{phys_where}.region.startLine must be a non-negative integer")
    return path, start_line


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash relative path."""
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    while path.startswith("./"):
        path = path[2:]
    return path


def _check_level(value: object, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    return value  # type: ignore[return-value]


def _require_mapping(obj: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    value = obj.get(key)
    if not isinstance(value, Mapping):
        raise SarifError(f"{where}.{key} is required and must be an object")
    return value


def _require_str(obj: Mapping[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where}.{key} is required and must be a non-empty string")
    return value
