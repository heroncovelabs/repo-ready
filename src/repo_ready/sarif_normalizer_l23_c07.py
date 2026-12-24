"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF log as JSON text, bytes, or an already decoded
mapping and returns one :class:`Finding` per result, in document order.  The
parser fails closed: anything that is not valid JSON, is not a SARIF 2.1.0
log, or lacks a required run/result field raises :class:`SarifError` instead
of silently dropping data, so a broken scanner upload can never make a CI
gate pass.

Required fields are ``version`` (``"2.1.0"``), ``runs`` (a list), and per run
``tool.driver.name`` and ``results`` (a list).  Every result needs a rule
identifier (``ruleId`` or ``rule.id``) and ``message.text``.  A missing
``level`` falls back to the rule's ``defaultConfiguration.level`` and then to
SARIF's default of ``"warning"``.

Fingerprints are SHA-256 digests of the rule identifier, the normalized
artifact path, the whitespace-collapsed message, and the region snippet when
present.  Tool name, line and column numbers, and severity are excluded so
the same issue reported by several tools, or shifted by unrelated edits,
keeps one stable identity.  Only the standard library is used.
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
LEVELS = ("error", "warning", "note", "none")


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks a required field."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    fingerprint: str


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Return the findings of every run in the SARIF log ``source``.

    Raises :class:`SarifError` when ``source`` is not valid JSON, is not a
    SARIF 2.1.0 log, or misses a required run or result field.
    """
    if isinstance(source, (str, bytes)):
        try:
            log = json.loads(source)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from None
    else:
        log = source

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must have a 'runs' list")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def fingerprint(rule_id: str, path: str, message: str, snippet: str = "") -> str:
    """Return the stable SHA-256 hex content fingerprint of a finding."""
    canonical = json.dumps(
        {
            "message": " ".join(message.split()),
            "path": normalize_path(path),
            "rule": rule_id,
            "snippet": " ".join(snippet.split()),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Return ``uri`` as a forward-slash path without ``file://`` or ``./``."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def _parse_run(run: object, where: str) -> list[Finding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    driver = _mapping(_mapping(run, "tool", where), "driver", f"{where}.tool")
    tool = _text(driver, "name", f"{where}.tool.driver")
    rule_levels = _rule_levels(driver, f"{where}.tool.driver")

    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where} must have a 'results' list")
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
        rule_id = _text(rule, "id", rule_where)
        config = rule.get("defaultConfiguration")
        if isinstance(config, Mapping) and "level" in config:
            levels[rule_id] = _level(config["level"], f"{rule_where}.defaultConfiguration")
    return levels


def _parse_result(
    result: object, tool: str, rule_levels: Mapping[str, str], where: str
) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    if "ruleId" in result:
        rule_id = _text(result, "ruleId", where)
    elif isinstance(result.get("rule"), Mapping):
        rule_id = _text(result["rule"], "id", f"{where}.rule")
    else:
        raise SarifError(f"{where} is missing 'ruleId'")

    message = _text(_mapping(result, "message", where), "text", f"{where}.message")
    if "level" in result:
        level = _level(result["level"], where)
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)

    path, start_line, snippet = _location(result, where)
    return Finding(
        tool=tool,
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, path, message, snippet),
    )


def _location(result: Mapping[str, Any], where: str) -> tuple[str, int | None, str]:
    """Return path, start line, and snippet of the first physical location."""
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
    if not locations:
        return "", None, ""
    location = locations[0]
    loc_where = f"{where}.locations[0]"
    if not isinstance(location, Mapping):
        raise SarifError(f"{loc_where} must be an object")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None, ""
    if not isinstance(physical, Mapping):
        raise SarifError(f"{loc_where}.physicalLocation must be an object")
    phys_where = f"{loc_where}.physicalLocation"

    path = ""
    if "artifactLocation" in physical:
        artifact = _mapping(physical, "artifactLocation", phys_where)
        path = normalize_path(_text(artifact, "uri", f"{phys_where}.artifactLocation"))

    start_line: int | None = None
    snippet = ""
    if "region" in physical:
        region = _mapping(physical, "region", phys_where)
        region_where = f"{phys_where}.region"
        if "startLine" in region:
            start_line = region["startLine"]
            if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
                raise SarifError(f"{region_where}.startLine must be a positive integer")
        if "snippet" in region:
            snippet = _mapping(region, "snippet", region_where).get("text", "")
            if not isinstance(snippet, str):
                raise SarifError(f"{region_where}.snippet.text must be a string")
    return path, start_line, snippet


def _mapping(parent: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise SarifError(f"{where}.{key} must be an object")
    return value


def _text(parent: Mapping[str, Any], key: str, where: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where}.{key} must be a non-empty string")
    return value


def _level(value: object, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    return str(value)
