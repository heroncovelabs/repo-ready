"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

``parse_sarif`` accepts a SARIF document (JSON text, bytes, or an already
decoded mapping) and returns one :class:`SarifFinding` per result.  Parsing
fails closed: any structural problem or missing required field raises
:class:`SarifError` instead of silently dropping results, so a broken scanner
upload can never make a CI gate pass.

Required fields per run are ``tool.driver.name`` and ``results``; per result
they are a rule identifier (``ruleId`` or ``rule.id``) and ``message.text``.
The severity is taken from ``level``, falling back to the rule's
``defaultConfiguration.level`` and then the SARIF default (``warning``, or
``none`` for results whose ``kind`` is not ``fail``).

The fingerprint is a SHA-256 over the rule identifier, the normalized
artifact path and the whitespace-collapsed message.  Tool name, line numbers
and severity are excluded so the same issue reported by several tools, or
shifted by unrelated edits, keeps the same fingerprint.  Only stdlib is used.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("none", "note", "warning", "error")


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or misses required fields."""


@dataclass(frozen=True)
class SarifFinding:
    """One normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    fingerprint: str


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[SarifFinding]:
    """Return the normalized findings of every run in a SARIF 2.1.0 log."""
    if isinstance(source, (str, bytes)):
        try:
            document = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    else:
        document = source
    if not isinstance(document, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if document.get("version") != SARIF_VERSION:
        raise SarifError(f"SARIF log version must be {SARIF_VERSION!r}")
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log 'runs' must be a list")

    findings: list[SarifFinding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return the stable SHA-256 content fingerprint for a finding."""
    canonical = json.dumps(
        {"message": " ".join(message.split()), "path": normalize_path(path), "rule": rule_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash relative path."""
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def _parse_run(run: object, where: str) -> list[SarifFinding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    driver = _mapping(_mapping(run, "tool", where), "driver", f"{where}.tool")
    tool = _text(driver, "name", f"{where}.tool.driver")
    default_levels = _rule_default_levels(driver, f"{where}.tool.driver")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be a list")
    return [
        _parse_result(result, tool, default_levels, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(
    result: object, tool: str, default_levels: Mapping[str, str], where: str
) -> SarifFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not isinstance(rule_id, str) or not rule_id:
        raise SarifError(f"{where} is missing 'ruleId'")
    message = _text(_mapping(result, "message", where), "text", f"{where}.message")
    level = _level(result, default_levels.get(rule_id), where)
    path, start_line = _location(result, where)
    return SarifFinding(
        tool=tool,
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, path, message),
    )


def _rule_default_levels(driver: Mapping[str, Any], where: str) -> dict[str, str]:
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.rules must be a list")
    levels: dict[str, str] = {}
    for index, rule in enumerate(rules):
        rule_where = f"{where}.rules[{index}]"
        if not isinstance(rule, Mapping):
            raise SarifError(f"{rule_where} must be an object")
        rule_id = _text(rule, "id", rule_where)
        config = rule.get("defaultConfiguration")
        if config is None:
            continue
        if not isinstance(config, Mapping):
            raise SarifError(f"{rule_where}.defaultConfiguration must be an object")
        if "level" in config:
            levels[rule_id] = _checked_level(config["level"], f"{rule_where}.defaultConfiguration")
    return levels


def _level(result: Mapping[str, Any], rule_default: str | None, where: str) -> str:
    if "level" in result:
        return _checked_level(result["level"], where)
    if rule_default is not None:
        return rule_default
    kind = result.get("kind", "fail")
    return "warning" if kind == "fail" else "none"


def _checked_level(level: object, where: str) -> str:
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    return str(level)


def _location(result: Mapping[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
    if not locations:
        return "", None
    first = locations[0]
    if not isinstance(first, Mapping):
        raise SarifError(f"{where}.locations[0] must be an object")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", None
    physical_where = f"{where}.locations[0].physicalLocation"
    if not isinstance(physical, Mapping):
        raise SarifError(f"{physical_where} must be an object")
    artifact = _mapping(physical, "artifactLocation", physical_where)
    path = normalize_path(_text(artifact, "uri", f"{physical_where}.artifactLocation"))
    region = physical.get("region")
    if region is None:
        return path, None
    if not isinstance(region, Mapping):
        raise SarifError(f"{physical_where}.region must be an object")
    start_line = region.get("startLine")
    if start_line is None:
        return path, None
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{physical_where}.region.startLine must be a positive integer")
    return path, start_line


def _mapping(container: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    value = container.get(key)
    if not isinstance(value, Mapping):
        raise SarifError(f"{where}.{key} must be an object")
    return value


def _text(container: Mapping[str, Any], key: str, where: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where}.{key} must be a non-empty string")
    return value
