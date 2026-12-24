"""SARIF 2.1.0 parsing and finding normalization.

``parse_sarif`` validates a SARIF log (JSON text, bytes or an already decoded
mapping) and returns one :class:`SarifFinding` per result, sorted
deterministically.  Validation fails closed: any structural problem or missing
required run/result field raises :class:`SarifError` instead of silently
dropping data.

Each finding carries a content fingerprint: a SHA-256 over the rule
identifier, normalized artifact path, start line and whitespace-normalized
message.  The tool name and severity are excluded so the same issue reported
by several tools, or re-classified by one, keeps the same fingerprint.
Uses the standard library only.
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
_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class SarifFinding:
    """A normalized SARIF result.

    ``tools`` holds every tool that reported the finding (one entry until
    findings are merged).  ``path`` is empty and ``start_line`` is 0 when the
    result has no physical location.
    """

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]


def level_rank(level: str) -> int:
    """Return the sort rank of ``level``; lower is more severe."""
    return _LEVEL_RANK[level]


def sort_key(finding: SarifFinding) -> tuple[Any, ...]:
    """Deterministic ordering: severity, then location, rule and fingerprint."""
    return (
        level_rank(finding.level),
        finding.path,
        finding.start_line,
        finding.rule_id,
        finding.fingerprint,
        finding.tools,
    )


def normalize_path(uri: str) -> str:
    """Return a forward-slash, repository-relative form of ``uri``."""
    path = uri.replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def normalize_message(text: str) -> str:
    """Collapse runs of whitespace so formatting differences do not matter."""
    return " ".join(text.split())


def compute_fingerprint(rule_id: str, path: str, start_line: int, message: str) -> str:
    """Return the SHA-256 hex content fingerprint for a normalized result."""
    canonical = json.dumps(
        {"line": start_line, "message": message, "path": path, "rule": rule_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[SarifFinding]:
    """Parse and validate a SARIF 2.1.0 log, returning sorted findings."""
    if isinstance(source, (str, bytes)):
        try:
            log = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    else:
        log = source

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log 'runs' must be an array")

    findings: list[SarifFinding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return sorted(findings, key=sort_key)


def _parse_run(run: Any, where: str) -> list[SarifFinding]:
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool.driver is required")
    tool_name = _required_text(driver, "name", f"{where}.tool.driver")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, tool_name, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(result: Any, tool_name: str, where: str) -> SarifFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId is required")

    message = result.get("message")
    if not isinstance(message, Mapping):
        raise SarifError(f"{where}.message is required")
    text = normalize_message(_required_text(message, "text", f"{where}.message"))

    level = result.get("level", DEFAULT_LEVEL)
    if level not in _LEVEL_RANK:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    path, start_line = _primary_location(result.get("locations"), where)
    rule_id = rule_id.strip()
    return SarifFinding(
        fingerprint=compute_fingerprint(rule_id, path, start_line, text),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        tools=(tool_name,),
    )


def _primary_location(locations: Any, where: str) -> tuple[str, int]:
    if locations is None or locations == []:
        return "", 0
    if not isinstance(locations, list) or not isinstance(locations[0], Mapping):
        raise SarifError(f"{where}.locations must be an array of objects")
    physical = locations[0].get("physicalLocation")
    where = f"{where}.locations[0].physicalLocation"
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where} must be an object")

    artifact = physical.get("artifactLocation")
    if not isinstance(artifact, Mapping):
        raise SarifError(f"{where}.artifactLocation is required")
    path = normalize_path(_required_text(artifact, "uri", f"{where}.artifactLocation"))

    region = physical.get("region")
    if region is None:
        return path, 0
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.region must be an object")
    start_line = region.get("startLine", 0)
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 0:
        raise SarifError(f"{where}.region.startLine must be a non-negative integer")
    return path, start_line


def _required_text(container: Mapping[str, Any], key: str, where: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where}.{key} must be a non-empty string")
    return value
