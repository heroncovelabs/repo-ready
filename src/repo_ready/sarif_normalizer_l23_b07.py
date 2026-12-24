"""SARIF 2.1.0 parsing, finding normalization, and content fingerprints.

``parse_sarif`` turns a SARIF 2.1.0 log (JSON text, bytes, or an already
decoded mapping) into a flat, deterministically ordered list of
:class:`Finding` objects.  Parsing fails closed: any structural problem or
missing required run/result field raises :class:`SarifError` instead of
silently dropping data, so a broken report can never make a CI gate pass.

Each finding carries a stable SHA-256 content fingerprint covering the rule
identifier, the normalized artifact path, and the whitespace-collapsed
message.  The producing tool, severity, and line/column numbers are excluded
so the same issue reported by several tools, re-classified, or shifted by
unrelated edits keeps one identity for deduplication and baselines.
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
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    tools: tuple[str, ...]


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log into findings sorted by path, line, and rule."""
    log = _decode(source)
    version = log.get("version")
    if version != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log field 'runs' must be a list")

    findings = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _tool_name(run, where)
        rule_levels = _rule_levels(run, where)
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be a list")
        for result_index, result in enumerate(results):
            findings.append(
                _normalize_result(result, tool, rule_levels, f"{where}.results[{result_index}]")
            )
    return sorted(findings, key=sort_key)


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return the SHA-256 hex content fingerprint for a finding's identity."""
    canonical = json.dumps(
        {"message": _collapse_whitespace(message), "path": path, "rule": rule_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sort_key(finding: Finding) -> tuple[str, int, str, str]:
    """Deterministic ordering key shared by the normalizer and the gate."""
    line = finding.start_line if finding.start_line is not None else 0
    return (finding.path, line, finding.rule_id, finding.fingerprint)


def _decode(source: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    if not isinstance(source, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return source


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name is required")
    return name.strip()


def _rule_levels(run: Mapping[str, Any], where: str) -> dict[str, str]:
    """Map rule ids to their ``defaultConfiguration.level``, when declared."""
    rules = run["tool"]["driver"].get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.tool.driver.rules must be a list")
    levels = {}
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping) or not isinstance(rule.get("id"), str):
            raise SarifError(f"{where}.tool.driver.rules[{index}].id is required")
        config = rule.get("defaultConfiguration")
        if isinstance(config, Mapping) and "level" in config:
            levels[rule["id"]] = _check_level(config["level"], f"{where}.tool.driver.rules[{index}]")
    return levels


def _normalize_result(
    result: object, tool: str, rule_levels: Mapping[str, str], where: str
) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId is required")
    rule_id = rule_id.strip()

    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text is required")

    if "level" in result:
        level = _check_level(result["level"], where)
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)

    path, start_line = _primary_location(result, where)
    return Finding(
        fingerprint=fingerprint(rule_id, path, text),
        rule_id=rule_id,
        level=level,
        message=_collapse_whitespace(text),
        path=path,
        start_line=start_line,
        tools=(tool,),
    )


def _check_level(level: object, where: str) -> str:
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    return str(level)


def _primary_location(result: Mapping[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
    if not locations:
        return "", None
    location = locations[0]
    if not isinstance(location, Mapping):
        raise SarifError(f"{where}.locations[0] must be an object")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")

    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    if not isinstance(uri, str) or not uri.strip():
        raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation.uri is required")

    start_line = None
    region = physical.get("region")
    if region is not None:
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
        start_line = region.get("startLine")
        if start_line is not None and (
            isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1
        ):
            raise SarifError(f"{where}.locations[0].physicalLocation.region.startLine is invalid")
    return _normalize_uri(uri), start_line


def _normalize_uri(uri: str) -> str:
    """Normalize an artifact URI to a relative POSIX path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    while path.startswith("./"):
        path = path[2:]
    return str(PurePosixPath(path))


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())
