"""Strict SARIF 2.1.0 parsing and finding normalization.

``parse_sarif`` loads a SARIF log (JSON text, bytes or an already decoded
mapping) and validates the parts the triage engine relies on, raising
``SarifError`` on anything malformed so callers fail closed instead of
silently gating on partial data.  ``normalize_log`` flattens every result of
every run into ``Finding`` records carrying a stable content fingerprint.

The fingerprint hashes the rule id, the artifact URI and the
whitespace-collapsed message text.  Tool names and line numbers are left out
on purpose: the same issue reported by two tools merges into one finding, and
a finding keeps its fingerprint (and therefore its baseline suppression) when
unrelated edits shift it to another line.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
# Most severe first; "warning" is the SARIF default when a result has no level.
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF log or baseline is structurally invalid."""


@dataclass(frozen=True)
class Finding:
    """One normalized result; ``tools`` lists every tool that reported it."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int | None
    tools: tuple[str, ...]


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Return the validated SARIF log decoded from ``source``.

    Raises ``SarifError`` if the JSON is invalid, ``version`` is not
    ``2.1.0``, ``runs`` is not a list, a run lacks ``tool.driver.name`` or a
    ``results`` list, or any result is malformed (see ``_validate_result``).
    """
    if isinstance(source, Mapping):
        log: Any = source
    else:
        try:
            log = json.loads(source)
        except (TypeError, ValueError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from None
    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")
    for run_index, run in enumerate(runs):
        _validate_run(run, f"runs[{run_index}]")
    return dict(log)


def normalize_log(log: Mapping[str, Any]) -> list[Finding]:
    """Return the findings of a validated ``log``, sorted deterministically."""
    findings = []
    for run in log["runs"]:
        tool = run["tool"]["driver"]["name"].strip()
        for result in run["results"]:
            findings.append(_normalize_result(result, tool))
    return sorted(findings, key=sort_key)


def load_findings(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse, validate and normalize one SARIF log in a single step."""
    return normalize_log(parse_sarif(source))


def fingerprint(rule_id: str, uri: str, message: str) -> str:
    """Return the stable content fingerprint for one finding."""
    payload = "\0".join((rule_id, uri, " ".join(message.split())))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sort_key(finding: Finding) -> tuple[Any, ...]:
    """Order findings by severity, then location, rule and fingerprint."""
    line = finding.start_line if finding.start_line is not None else 0
    return (
        LEVELS.index(finding.level),
        finding.uri,
        line,
        finding.rule_id,
        finding.fingerprint,
        finding.tools,
    )


def _validate_run(run: Any, where: str) -> None:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name is required")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    for result_index, result in enumerate(results):
        _validate_result(result, f"{where}.results[{result_index}]")


def _validate_result(result: Any, where: str) -> None:
    """Require a rule id, message text, a known level and well-formed locations."""
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    if not _rule_id(result):
        raise SarifError(f"{where}.ruleId is required")
    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text is required")
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level is invalid: {level!r}")
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    for location_index, location in enumerate(locations):
        _validate_location(location, f"{where}.locations[{location_index}]")


def _validate_location(location: Any, where: str) -> None:
    if not isinstance(location, Mapping):
        raise SarifError(f"{where} must be an object")
    physical = location.get("physicalLocation")
    if physical is None:
        return
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.physicalLocation must be an object")
    artifact = physical.get("artifactLocation")
    if artifact is not None:
        uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
        if not isinstance(uri, str):
            raise SarifError(f"{where}.physicalLocation.artifactLocation.uri must be a string")
    region = physical.get("region")
    if region is not None:
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}.physicalLocation.region must be an object")
        line = region.get("startLine")
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            raise SarifError(f"{where}.physicalLocation.region.startLine must be a positive integer")


def _rule_id(result: Mapping[str, Any]) -> str:
    """Return ``ruleId``, falling back to ``rule.id`` as SARIF allows."""
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    return rule_id.strip() if isinstance(rule_id, str) else ""


def _normalize_result(result: Mapping[str, Any], tool: str) -> Finding:
    """Build a ``Finding`` from the first physical location of a validated result."""
    rule_id = _rule_id(result)
    message = " ".join(result["message"]["text"].split())
    uri, start_line = "", None
    for location in result.get("locations", []):
        physical = location.get("physicalLocation")
        if physical is not None:
            uri = (physical.get("artifactLocation") or {}).get("uri", "").strip()
            start_line = (physical.get("region") or {}).get("startLine")
            break
    return Finding(
        fingerprint=fingerprint(rule_id, uri, message),
        rule_id=rule_id,
        level=result.get("level", DEFAULT_LEVEL),
        message=message,
        uri=uri,
        start_line=start_line,
        tools=(tool,),
    )
