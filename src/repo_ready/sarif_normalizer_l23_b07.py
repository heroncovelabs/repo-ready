"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF log as JSON text or an already decoded
mapping and returns one :class:`SarifFinding` per result, sorted so equal
logs always yield equal output.  Parsing fails closed: any structural problem
(wrong version, missing ``runs``/``tool.driver.name``/``results``, a result
without a rule id or message text, malformed locations or levels) raises
:class:`SarifError` instead of silently dropping data.

Each finding carries a stable SHA-256 content fingerprint over the rule id,
the normalized artifact path, the start line, and the whitespace-collapsed
message.  The reporting tool is deliberately excluded so the same issue
reported by several tools collapses to one fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
# SARIF 2.1.0 section 3.27.10: a result without ``level`` defaults to warning.
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class SarifFinding:
    """One normalized SARIF result."""

    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]
    fingerprint: str


def parse_sarif(log: str | bytes | Mapping[str, Any]) -> list[SarifFinding]:
    """Return the normalized findings of every run in ``log``, sorted.

    Raises :class:`SarifError` when ``log`` is not valid SARIF 2.1.0.
    """
    if isinstance(log, (str, bytes)):
        try:
            log = json.loads(log)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from None
    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("'runs' must be a list")

    findings = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _tool_name(run, where)
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be a list")
        for result_index, result in enumerate(results):
            findings.append(_normalize_result(result, tool, f"{where}.results[{result_index}]"))
    return sorted(findings, key=finding_sort_key)


def fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return the SHA-256 hex content fingerprint for a finding."""
    canonical = json.dumps(
        [rule_id, normalize_path(path), start_line, " ".join(message.split())],
        ensure_ascii=True,
        separators=(",", ":"),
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


def finding_sort_key(finding: SarifFinding) -> tuple[Any, ...]:
    """Deterministic ordering: path, line, rule, message, fingerprint."""
    return (finding.path, finding.start_line, finding.rule_id, finding.message, finding.fingerprint)


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name is required")
    return name.strip()


def _normalize_result(result: object, tool: str, where: str) -> SarifFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId is required")

    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text is required")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    path, start_line = _location(result.get("locations"), where)
    return SarifFinding(
        rule_id=rule_id.strip(),
        level=level,
        message=text.strip(),
        path=path,
        start_line=start_line,
        tools=(tool,),
        fingerprint=fingerprint(rule_id.strip(), path, start_line, text),
    )


def _location(locations: object, where: str) -> tuple[str, int]:
    """Return ``(path, start_line)`` of the first location, or ``("", 0)``."""
    if locations is None:
        return "", 0
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
    if not locations:
        return "", 0
    first = locations[0]
    if not isinstance(first, Mapping):
        raise SarifError(f"{where}.locations[0] must be an object")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")
    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    if not isinstance(uri, str) or not uri.strip():
        raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation.uri is required")
    region = physical.get("region")
    if region is None:
        return normalize_path(uri.strip()), 0
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
    if "startLine" not in region:
        return normalize_path(uri.strip()), 0
    start_line = region["startLine"]
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{where}.locations[0].physicalLocation.region.startLine must be a positive integer")
    return normalize_path(uri.strip()), start_line
