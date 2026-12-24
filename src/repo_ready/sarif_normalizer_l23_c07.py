"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` decodes a SARIF JSON document and ``normalize_sarif`` turns a
decoded log into a sorted list of :class:`Finding` objects.  Both fail closed:
any structural problem (wrong version, missing ``runs``/``tool.driver.name``/
``results``, a result without a rule id or message text, an unknown level)
raises :class:`SarifError` instead of silently dropping data, so a broken
scanner upload can never make a CI gate pass.

Each finding carries a content fingerprint derived from its rule id,
normalized artifact path and whitespace-normalized message.  The tool name and
line number are deliberately excluded so the same issue reported by several
tools, or shifted by unrelated edits, keeps the same fingerprint.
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
    """One normalized SARIF result.

    ``tools`` is a sorted tuple so findings merged from several tools stay
    hashable and compare deterministically.
    """

    rule_id: str
    level: str
    message: str
    path: str
    line: int | None
    tools: tuple[str, ...]
    fingerprint: str


def parse_sarif(text: str | bytes) -> list[Finding]:
    """Decode SARIF JSON ``text`` and return its normalized findings."""
    try:
        log = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SarifError(f"invalid SARIF JSON: {exc}") from exc
    return normalize_sarif(log)


def normalize_sarif(log: Any) -> list[Finding]:
    """Return the findings of a decoded SARIF 2.1.0 ``log``, sorted by :func:`sort_key`."""
    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")
    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_normalize_run(run, f"runs[{run_index}]"))
    return sorted(findings, key=sort_key)


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return the stable SHA-256 content fingerprint of a finding."""
    payload = "\0".join((rule_id, path, " ".join(message.split())))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sort_key(finding: Finding) -> tuple[int, str, int, str, str]:
    """Order findings most severe first, then by location, rule and fingerprint."""
    line = finding.line if finding.line is not None else 0
    return (LEVELS.index(finding.level), finding.path, line, finding.rule_id, finding.fingerprint)


def _normalize_run(run: Any, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool_info = run.get("tool")
    driver = tool_info.get("driver") if isinstance(tool_info, Mapping) else None
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool.driver is required")
    tool = _required_text(driver.get("name"), f"{where}.tool.driver.name")
    rule_levels = _rule_levels(driver.get("rules", []), f"{where}.tool.driver.rules")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _normalize_result(result, tool, rule_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _rule_levels(rules: Any, where: str) -> dict[str, str]:
    """Map rule ids to their ``defaultConfiguration.level``, if declared."""
    if not isinstance(rules, list):
        raise SarifError(f"{where} must be an array")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise SarifError(f"{where}[{index}] must be an object")
        rule_id = _required_text(rule.get("id"), f"{where}[{index}].id")
        config = rule.get("defaultConfiguration")
        if isinstance(config, Mapping) and "level" in config:
            levels[rule_id] = _level(config["level"], f"{where}[{index}].defaultConfiguration.level")
    return levels


def _normalize_result(
    result: Any, tool: str, rule_levels: Mapping[str, str], where: str
) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _required_text(rule_id, f"{where}.ruleId")
    message = result.get("message")
    if not isinstance(message, Mapping):
        raise SarifError(f"{where}.message is required")
    text = " ".join(_required_text(message.get("text"), f"{where}.message.text").split())
    if "level" in result:
        level = _level(result["level"], f"{where}.level")
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)
    path, line = _location(result.get("locations", []), f"{where}.locations")
    return Finding(
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        line=line,
        tools=(tool,),
        fingerprint=fingerprint(rule_id, path, text),
    )


def _location(locations: Any, where: str) -> tuple[str, int | None]:
    """Return the normalized path and start line of the first location."""
    if not isinstance(locations, list):
        raise SarifError(f"{where} must be an array")
    if not locations:
        return "", None
    first = locations[0]
    physical = first.get("physicalLocation") if isinstance(first, Mapping) else None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}[0].physicalLocation is required")
    artifact = physical.get("artifactLocation")
    if not isinstance(artifact, Mapping):
        raise SarifError(f"{where}[0].physicalLocation.artifactLocation is required")
    path = _normalize_uri(
        _required_text(artifact.get("uri"), f"{where}[0].physicalLocation.artifactLocation.uri")
    )
    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}[0].physicalLocation.region must be an object")
    start_line = region.get("startLine")
    if start_line is None:
        return path, None
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{where}[0].physicalLocation.region.startLine must be a positive integer")
    return path, start_line


def _normalize_uri(uri: str) -> str:
    """Return ``uri`` as a forward-slash relative path without ``file://`` or ``./`` prefixes."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    while path.startswith("./"):
        path = path[2:]
    return path


def _level(value: Any, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}; got {value!r}")
    return value


def _required_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value.strip()
