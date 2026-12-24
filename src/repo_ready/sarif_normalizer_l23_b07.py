"""SARIF 2.1.0 parsing and finding normalization (stdlib only).

``parse_sarif`` accepts a SARIF log as JSON text/bytes or as an already decoded
mapping and returns one :class:`Finding` per result.  Malformed input fails
closed: any structural problem (not JSON, wrong version, missing ``runs``,
``tool.driver.name``, ``ruleId`` or ``message.text``, unknown ``level``, bad
``startLine``) raises :class:`SarifError` instead of being skipped.

Fingerprints are content based and deterministic: they hash the rule id, the
normalized artifact path and the message, but not the tool name or line
number, so the same defect reported by two tools, or after code moved, gets
the same fingerprint.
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
LEVEL_RANK = {"error": 0, "warning": 1, "note": 2, "none": 3}


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result.

    ``path`` is empty when the result has no location and ``line`` is ``0``
    when no start line is given.
    """

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    fingerprint: str


def fingerprint_for(rule_id: str, path: str, message: str) -> str:
    """Return the SHA-256 hex fingerprint of a finding's content."""
    canonical = json.dumps(
        {"message": message, "path": path, "rule": rule_id},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_sarif(source: Any) -> list[Finding]:
    """Parse a SARIF 2.1.0 log and return its results as :class:`Finding` objects.

    ``source`` may be ``str``/``bytes`` holding JSON or a mapping already
    decoded from JSON.  Results keep their input order.  Raises
    :class:`SarifError` for any malformed input.
    """
    if isinstance(source, (str, bytes, bytearray)):
        try:
            doc = json.loads(source)
        except ValueError as exc:
            raise SarifError("SARIF input is not valid JSON") from exc
    else:
        doc = source
    if not isinstance(doc, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if doc.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = doc.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log requires a non-empty 'runs' array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def _parse_run(run: Any, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    if not isinstance(tool, Mapping):
        raise SarifError(f"{where} requires a 'tool' object")
    driver = tool.get("driver")
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool requires a 'driver' object")
    tool_name = _required_text(driver, "name", f"{where}.tool.driver")

    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.tool.driver.rules must be an array")
    rules_by_id = _index_rules(rules, f"{where}.tool.driver.rules")

    results = run.get("results", [])
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")

    return [
        _parse_result(result, tool_name, rules, rules_by_id, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _index_rules(rules: list[Any], where: str) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for position, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise SarifError(f"{where}[{position}] must be an object")
        rule_id = _required_text(rule, "id", f"{where}[{position}]")
        index.setdefault(rule_id, rule)
    return index


def _parse_result(
    result: Any,
    tool_name: str,
    rules: list[Any],
    rules_by_id: Mapping[str, Mapping[str, Any]],
    where: str,
) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = _result_rule_id(result, rules, where)
    message_obj = result.get("message")
    if not isinstance(message_obj, Mapping):
        raise SarifError(f"{where} requires a 'message' object")
    message = _required_text(message_obj, "text", f"{where}.message")

    level = result.get("level")
    if level is None:
        rule = rules_by_id.get(rule_id, {})
        configuration = rule.get("defaultConfiguration")
        level = (
            configuration.get("level")
            if isinstance(configuration, Mapping)
            else None
        ) or DEFAULT_LEVEL
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    path, line = _location(result.get("locations"), f"{where}.locations")
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        line=line,
        fingerprint=fingerprint_for(rule_id, path, message),
    )


def _result_rule_id(result: Mapping[str, Any], rules: list[Any], where: str) -> str:
    rule_id = result.get("ruleId")
    if rule_id is None and "ruleIndex" in result:
        index = result["ruleIndex"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(rules):
            raise SarifError(f"{where}.ruleIndex does not reference a rule")
        rule = rules[index]
        rule_id = rule.get("id") if isinstance(rule, Mapping) else None
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where} requires a non-empty 'ruleId'")
    return rule_id.strip()


def _location(raw: Any, where: str) -> tuple[str, int]:
    if raw is None:
        return "", 0
    if not isinstance(raw, list) or not raw:
        raise SarifError(f"{where} must be a non-empty array when present")
    first = raw[0]
    if not isinstance(first, Mapping):
        raise SarifError(f"{where}[0] must be an object")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}[0].physicalLocation must be an object")

    path = ""
    artifact = physical.get("artifactLocation")
    if artifact is not None:
        if not isinstance(artifact, Mapping):
            raise SarifError(f"{where}[0].physicalLocation.artifactLocation must be an object")
        uri = artifact.get("uri")
        if uri is not None:
            if not isinstance(uri, str):
                raise SarifError(f"{where}[0] artifact uri must be a string")
            path = _normalize_uri(uri)

    line = 0
    region = physical.get("region")
    if region is not None:
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}[0].physicalLocation.region must be an object")
        start = region.get("startLine")
        if start is not None:
            if isinstance(start, bool) or not isinstance(start, int) or start < 1:
                raise SarifError(f"{where}[0] startLine must be a positive integer")
            line = start
    return path, line


def _normalize_uri(uri: str) -> str:
    cleaned = uri.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _required_text(obj: Mapping[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} requires a non-empty '{key}' string")
    return value.strip()
