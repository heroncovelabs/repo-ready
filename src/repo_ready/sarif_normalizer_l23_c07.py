"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts SARIF JSON text (or an already decoded mapping) and
returns a list of :class:`Finding` objects, one per result.  Parsing fails
closed: any structural problem or missing required run/result field raises
:class:`SarifError` instead of silently dropping data, so a broken report can
never make a CI gate pass.

Each finding carries a content fingerprint computed from the rule identifier,
the normalized artifact path and the whitespace-normalized message.  Tool
name, line numbers and severity are deliberately excluded so the same issue
reported by several tools, or shifted by unrelated edits, keeps one identity.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
LEVEL_RANK = {"none": 0, "note": 1, "warning": 2, "error": 3}
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or misses required fields."""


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


def compute_fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        [rule_id, normalize_path(path), normalize_message(message)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash relative path."""
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def normalize_message(text: str) -> str:
    """Collapse runs of whitespace so formatting changes keep the fingerprint."""
    return " ".join(text.split())


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log and return its findings in document order."""
    document = _decode(source)
    if document.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise SarifError("'runs' must be an array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def _decode(source: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        document: object = source
    else:
        try:
            document = json.loads(source)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    if not isinstance(document, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return document


def _parse_run(run: object, where: str) -> list[Finding]:
    run = _require_mapping(run, where)
    driver = _require_mapping(
        _require_mapping(run.get("tool"), f"{where}.tool").get("driver"),
        f"{where}.tool.driver",
    )
    tool = _require_text(driver.get("name"), f"{where}.tool.driver.name")
    rule_levels = _rule_levels(driver, f"{where}.tool.driver")

    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, f"{where}.results[{index}]", tool, rule_levels)
        for index, result in enumerate(results)
    ]


def _rule_levels(driver: Mapping[str, Any], where: str) -> dict[str, str]:
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.rules must be an array")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        rule_where = f"{where}.rules[{index}]"
        rule = _require_mapping(rule, rule_where)
        rule_id = _require_text(rule.get("id"), f"{rule_where}.id")
        config = rule.get("defaultConfiguration")
        if config is None:
            continue
        level = _require_mapping(config, f"{rule_where}.defaultConfiguration").get("level")
        if level is not None:
            levels[rule_id] = _require_level(level, f"{rule_where}.defaultConfiguration.level")
    return levels


def _parse_result(
    result: object, where: str, tool: str, rule_levels: Mapping[str, str]
) -> Finding:
    result = _require_mapping(result, where)
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _require_text(rule_id, f"{where}.ruleId")

    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _require_text(message.get("text"), f"{where}.message.text")

    level = result.get("level")
    if level is None:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)
    level = _require_level(level, f"{where}.level")

    path, start_line = _primary_location(result, where)
    return Finding(
        fingerprint=compute_fingerprint(rule_id, path, text),
        rule_id=rule_id,
        level=level,
        message=normalize_message(text),
        path=normalize_path(path),
        start_line=start_line,
        tools=(tool,),
    )


def _primary_location(result: Mapping[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", None

    loc_where = f"{where}.locations[0]"
    location = _require_mapping(locations[0], loc_where)
    physical = _require_mapping(location.get("physicalLocation"), f"{loc_where}.physicalLocation")
    artifact = _require_mapping(
        physical.get("artifactLocation"), f"{loc_where}.physicalLocation.artifactLocation"
    )
    uri = _require_text(artifact.get("uri"), f"{loc_where}.physicalLocation.artifactLocation.uri")

    region = physical.get("region")
    if region is None:
        return uri, None
    region = _require_mapping(region, f"{loc_where}.physicalLocation.region")
    start_line = region.get("startLine")
    if start_line is not None and (
        not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1
    ):
        raise SarifError(f"{loc_where}.physicalLocation.region.startLine must be a positive integer")
    return uri, start_line


def _require_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value


def _require_level(value: object, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}")
    return str(value)
