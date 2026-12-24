"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF log as JSON text, bytes or an already decoded
mapping and returns one :class:`NormalizedFinding` per result, sorted so equal
logs always yield equal lists.  Parsing fails closed: any structural problem
(wrong version, missing ``runs``/``tool.driver.name``/``results``, a result
without a rule id or message text, an unknown level, ...) raises
:class:`SarifError` instead of silently dropping data.

Each finding carries a content fingerprint (SHA-256 over the rule id, the
normalized artifact path and the whitespace-collapsed message).  The tool name,
line numbers and level are deliberately excluded so the same issue reported by
several tools, or shifted by unrelated edits, keeps the same fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
DEFAULT_LEVEL = "warning"
# Most severe first.
LEVEL_ORDER = ("error", "warning", "note", "none")


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or missing required fields."""


@dataclass(frozen=True)
class NormalizedFinding:
    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    fingerprint: str


def parse_sarif(log: str | bytes | Mapping[str, Any]) -> list[NormalizedFinding]:
    """Return the normalized findings of every run in ``log``.

    Findings are sorted by ``(fingerprint, tool, path, start_line, level)``.
    Raises :class:`SarifError` for invalid JSON or invalid SARIF structure.
    """
    if isinstance(log, (str, bytes)):
        try:
            log = json.loads(log)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from None
    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log 'runs' must be an array")

    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return sorted(findings, key=_sort_key)


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return the SHA-256 hex content fingerprint for a finding."""
    canonical = json.dumps(
        {"message": _collapse(message), "path": normalize_path(path), "rule": rule_id.strip()},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash relative path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def _parse_run(run: object, where: str) -> list[NormalizedFinding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool.driver must be an object")
    tool_name = _required_text(driver, "name", f"{where}.tool.driver")
    rule_levels = _rule_levels(driver, f"{where}.tool.driver")

    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, tool_name, rule_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _rule_levels(driver: Mapping[str, Any], where: str) -> dict[str, str]:
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.rules must be an array")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        rule_where = f"{where}.rules[{index}]"
        if not isinstance(rule, Mapping):
            raise SarifError(f"{rule_where} must be an object")
        rule_id = _required_text(rule, "id", rule_where)
        config = rule.get("defaultConfiguration", {})
        if not isinstance(config, Mapping):
            raise SarifError(f"{rule_where}.defaultConfiguration must be an object")
        if "level" in config:
            levels[rule_id] = _level(config["level"], f"{rule_where}.defaultConfiguration")
    return levels


def _parse_result(
    result: object, tool_name: str, rule_levels: Mapping[str, str], where: str
) -> NormalizedFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = _result_rule_id(result, where)
    message = result.get("message")
    if not isinstance(message, Mapping):
        raise SarifError(f"{where}.message must be an object")
    text = _collapse(_required_text(message, "text", f"{where}.message"))
    if "level" in result:
        level = _level(result["level"], where)
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)
    path, start_line = _primary_location(result, where)
    return NormalizedFinding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, path, text),
    )


def _result_rule_id(result: Mapping[str, Any], where: str) -> str:
    if "ruleId" in result:
        return _required_text(result, "ruleId", where)
    rule = result.get("rule")
    if isinstance(rule, Mapping) and "id" in rule:
        return _required_text(rule, "id", f"{where}.rule")
    raise SarifError(f"{where} is missing 'ruleId'")


def _primary_location(result: Mapping[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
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
    artifact = physical.get("artifactLocation", {})
    if not isinstance(artifact, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation must be an object")
    uri = artifact.get("uri", "")
    if not isinstance(uri, str):
        raise SarifError(f"{where}.locations[0] artifact 'uri' must be a string")
    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
    start_line = region.get("startLine")
    if start_line is not None and (
        isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1
    ):
        raise SarifError(f"{where}.locations[0] 'startLine' must be a positive integer")
    return normalize_path(uri), start_line


def _required_text(obj: Mapping[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} is missing required string {key!r}")
    return value.strip()


def _level(value: object, where: str) -> str:
    if value not in LEVEL_ORDER:
        raise SarifError(f"{where} has invalid level; expected one of {', '.join(LEVEL_ORDER)}")
    return value  # type: ignore[return-value]


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _sort_key(finding: NormalizedFinding) -> tuple[Any, ...]:
    return (
        finding.fingerprint,
        finding.tool,
        finding.path,
        finding.start_line or 0,
        LEVEL_ORDER.index(finding.level),
    )
