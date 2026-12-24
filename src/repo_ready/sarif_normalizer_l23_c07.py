"""SARIF 2.1.0 parsing and finding normalization (stdlib only).

``parse_sarif`` accepts a SARIF log as JSON text, bytes or an already decoded
mapping and returns one ``Finding`` per result, sorted deterministically.
Parsing fails closed: any structural problem or missing required run/result
field raises ``SarifError`` instead of silently dropping data, so a broken
scanner upload can never make a CI gate pass.

Each finding carries a content fingerprint derived from its rule id, location
and whitespace-normalized message.  The tool name and level are deliberately
excluded so the same issue reported by several tools (or re-rated between
releases) keeps the same fingerprint for deduplication and baselining.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
# Most severe first; SARIF's default result level is "warning".
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """A normalized SARIF result.

    ``tools`` is a sorted tuple of the tool names that reported the finding;
    it holds a single name until findings from several logs are merged.
    """

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]


def fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return a stable SHA-256 hex digest identifying a finding's content."""
    payload = "\0".join((rule_id, path, str(start_line), _normalize_message(message)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log into findings sorted by location and rule.

    Raises ``SarifError`` for invalid JSON, a version other than 2.1.0, a
    missing or malformed ``runs`` array, a run without ``tool.driver.name``
    or ``results``, or a result without a rule id or ``message.text``, with
    an unknown level, or with a malformed location.
    """
    log = _load(source)
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")

    findings = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _tool_name(run, where)
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where} must contain a 'results' array")
        for result_index, result in enumerate(results):
            findings.append(_normalize_result(result, tool, f"{where}.results[{result_index}]"))
    return sorted(findings, key=sort_key)


def sort_key(finding: Finding) -> tuple[str, int, str, str]:
    """Deterministic ordering: path, line, rule id, then fingerprint."""
    return (finding.path, finding.start_line, finding.rule_id, finding.fingerprint)


def _load(source: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from exc
    if not isinstance(source, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return source


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not _is_text(name):
        raise SarifError(f"{where} must contain a non-empty 'tool.driver.name'")
    return name.strip()


def _normalize_result(result: Any, tool: str, where: str) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not _is_text(rule_id):
        raise SarifError(f"{where} must contain a non-empty 'ruleId'")

    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not _is_text(text):
        raise SarifError(f"{where} must contain a non-empty 'message.text'")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where} has unknown level {level!r}")

    path, start_line = _location(result.get("locations", []), where)
    rule_id = rule_id.strip()
    text = _normalize_message(text)
    return Finding(
        fingerprint=fingerprint(rule_id, path, start_line, text),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        tools=(tool,),
    )


def _location(locations: Any, where: str) -> tuple[str, int]:
    """Return the primary (first) location as ``(uri, startLine)``.

    Results without locations map to ``("", 0)``; a missing region maps the
    line to ``0``.
    """
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", 0
    physical = locations[0].get("physicalLocation") if isinstance(locations[0], Mapping) else None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0] must contain a 'physicalLocation' object")
    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    if not _is_text(uri):
        raise SarifError(f"{where}.locations[0] must contain a non-empty 'artifactLocation.uri'")

    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
    start_line = region.get("startLine")
    if start_line is None:
        return uri.strip(), 0
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{where}.locations[0] has invalid 'region.startLine'")
    return uri.strip(), start_line


def _normalize_message(text: str) -> str:
    return " ".join(text.split())


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())
