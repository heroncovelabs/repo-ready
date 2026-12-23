"""SARIF 2.1.0 parsing, finding normalization and content fingerprints.

``parse_sarif`` validates a SARIF 2.1.0 log (JSON text, bytes or an already
decoded mapping) and fails closed with ``ValueError`` on malformed structure or
missing required run/result fields.  ``findings_from_sarif`` turns each result
into a :class:`Finding`, and ``merge_findings`` collapses findings that share a
content fingerprint (the same rule, location and message reported by one or
more tools) into a single finding.

The fingerprint is a SHA-256 over ``rule_id``, ``path``, ``line`` and
``message`` only, so it is stable across runs and independent of the tool
name, the order of runs and the order of results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


@dataclass(frozen=True)
class Finding:
    """One normalized static-analysis finding.

    ``path`` is ``""`` and ``line`` is ``0`` when the result has no location.
    ``tools`` is the sorted tuple of tool names that reported the finding.
    """

    rule_id: str
    level: str
    message: str
    path: str
    line: int
    tools: tuple[str, ...]
    fingerprint: str


def fingerprint(rule_id: str, path: str, line: int, message: str) -> str:
    """Return the stable hex SHA-256 content fingerprint of a finding."""
    payload = "\0".join((rule_id, path, str(line), message))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Parse and validate a SARIF 2.1.0 log, returning it as a dict.

    Raises ``ValueError`` for undecodable or non-JSON text, a non-object
    root, a ``version`` other than ``"2.1.0"``, an empty or missing ``runs``
    list, and any run or result missing its required fields.
    """
    log = _load(source)
    if log.get("version") != SARIF_VERSION:
        raise ValueError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("SARIF log requires a non-empty 'runs' list")
    for index, run in enumerate(runs):
        _validate_run(run, index)
    return dict(log)


def findings_from_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF log and return one :class:`Finding` per result, unmerged."""
    log = parse_sarif(source)
    findings: list[Finding] = []
    for run in log["runs"]:
        driver = run["tool"]["driver"]
        tool_name = driver["name"].strip()
        defaults = _rule_default_levels(driver)
        for result in run["results"]:
            rule_id = result["ruleId"].strip()
            level = _result_level(result, defaults.get(rule_id))
            message = result["message"]["text"].strip()
            path, line = _location(result)
            findings.append(
                Finding(
                    rule_id=rule_id,
                    level=level,
                    message=message,
                    path=path,
                    line=line,
                    tools=(tool_name,),
                    fingerprint=fingerprint(rule_id, path, line, message),
                )
            )
    return findings


def merge_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Collapse findings sharing a fingerprint into one finding.

    The merged finding keeps the most severe level among its members and the
    union of reporting tools.  The result is sorted by severity (most severe
    first), rule id, path, line, message and fingerprint.
    """
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        if not isinstance(finding, Finding):
            raise TypeError("merge_findings expects Finding instances")
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged: list[Finding] = []
    for fp in sorted(groups):
        members = groups[fp]
        first = members[0]
        level = min((m.level for m in members), key=LEVELS.index)
        tools = tuple(sorted({tool for m in members for tool in m.tools}))
        merged.append(
            Finding(
                rule_id=first.rule_id,
                level=level,
                message=first.message,
                path=first.path,
                line=first.line,
                tools=tools,
                fingerprint=fp,
            )
        )
    merged.sort(key=_sort_key)
    return merged


def _sort_key(finding: Finding) -> tuple[Any, ...]:
    return (
        LEVELS.index(finding.level),
        finding.rule_id,
        finding.path,
        finding.line,
        finding.message,
        finding.fingerprint,
    )


def _load(source: Any) -> dict[str, Any]:
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"SARIF input is not valid UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(f"SARIF input is not valid JSON: {exc}") from exc
    if not isinstance(source, Mapping):
        raise ValueError("SARIF log must be a JSON object")
    return dict(source)


def _validate_run(run: Any, index: int) -> None:
    where = f"runs[{index}]"
    if not isinstance(run, Mapping):
        raise ValueError(f"{where} must be an object")
    tool = run.get("tool")
    if not isinstance(tool, Mapping):
        raise ValueError(f"{where}.tool is required and must be an object")
    driver = tool.get("driver")
    if not isinstance(driver, Mapping):
        raise ValueError(f"{where}.tool.driver is required and must be an object")
    _require_text(driver.get("name"), f"{where}.tool.driver.name")
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError(f"{where}.tool.driver.rules must be a list")
    results = run.get("results")
    if not isinstance(results, list):
        raise ValueError(f"{where}.results is required and must be a list")
    for r_index, result in enumerate(results):
        _validate_result(result, f"{where}.results[{r_index}]")


def _validate_result(result: Any, where: str) -> None:
    if not isinstance(result, Mapping):
        raise ValueError(f"{where} must be an object")
    _require_text(result.get("ruleId"), f"{where}.ruleId")
    message = result.get("message")
    if not isinstance(message, Mapping):
        raise ValueError(f"{where}.message is required and must be an object")
    _require_text(message.get("text"), f"{where}.message.text")
    level = result.get("level")
    if level is not None and level not in LEVELS:
        raise ValueError(f"{where}.level must be one of {', '.join(LEVELS)}")
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise ValueError(f"{where}.locations must be a list")
    for loc in locations:
        if not isinstance(loc, Mapping):
            raise ValueError(f"{where}.locations entries must be objects")
        physical = loc.get("physicalLocation", {})
        if not isinstance(physical, Mapping):
            raise ValueError(f"{where}.locations physicalLocation must be an object")
        artifact = physical.get("artifactLocation", {})
        if not isinstance(artifact, Mapping) or (
            "uri" in artifact and not isinstance(artifact["uri"], str)
        ):
            raise ValueError(f"{where}.locations artifactLocation.uri must be a string")
        region = physical.get("region", {})
        if not isinstance(region, Mapping):
            raise ValueError(f"{where}.locations region must be an object")
        if "startLine" in region:
            start = region["startLine"]
            if isinstance(start, bool) or not isinstance(start, int) or start < 1:
                raise ValueError(f"{where}.locations region.startLine must be an integer >= 1")


def _require_text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required and must be a non-empty string")


def _rule_default_levels(driver: Mapping[str, Any]) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for rule in driver.get("rules", []):
        if not isinstance(rule, Mapping) or not isinstance(rule.get("id"), str):
            continue
        config = rule.get("defaultConfiguration", {})
        if isinstance(config, Mapping) and config.get("level") in LEVELS:
            defaults[rule["id"].strip()] = config["level"]
    return defaults


def _result_level(result: Mapping[str, Any], rule_default: str | None) -> str:
    level = result.get("level")
    if level is not None:
        return level
    return rule_default or DEFAULT_LEVEL


def _location(result: Mapping[str, Any]) -> tuple[str, int]:
    locations = result.get("locations") or []
    if not locations:
        return "", 0
    physical = locations[0].get("physicalLocation", {})
    uri = physical.get("artifactLocation", {}).get("uri", "")
    path = uri.replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    line = physical.get("region", {}).get("startLine", 0)
    return path, int(line)
