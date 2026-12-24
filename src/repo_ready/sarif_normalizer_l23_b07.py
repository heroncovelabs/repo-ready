"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF document as JSON text, bytes, or an already
decoded mapping and returns one :class:`Finding` per result.  Parsing fails
closed: any structural problem (wrong version, missing ``runs``, a run without
``tool.driver.name`` or ``results``, a result without a rule identifier or
message text, an unknown level) raises :class:`SarifError` rather than
silently dropping results that could hide real problems.

Each finding carries a content fingerprint: a SHA-256 over the rule
identifier, the normalized artifact path, the start line and the
whitespace-collapsed message.  The tool name is deliberately excluded so the
same issue reported by several tools (or by repeated runs) shares a
fingerprint and can be deduplicated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
# SARIF 2.1.0 section 3.27.10: a result without ``level`` defaults to warning.
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or missing required fields."""


@dataclass(frozen=True)
class Finding:
    """A single normalized SARIF result."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    tools: tuple[str, ...]


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Return the normalized findings of every run in ``document``.

    Raises :class:`SarifError` on invalid JSON or invalid SARIF structure.
    """
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if document.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _tool_name(run, where)
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be an array")
        for result_index, result in enumerate(results):
            findings.append(_normalize_result(result, tool, f"{where}.results[{result_index}]"))
    return findings


def fingerprint(rule_id: str, path: str, start_line: int | None, message: str) -> str:
    """Return the stable SHA-256 content fingerprint for a finding."""
    payload = json.dumps(
        [rule_id, path, start_line, " ".join(message.split())],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name is required")
    return name.strip()


def _normalize_result(result: object, tool: str, where: str) -> Finding:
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

    path, start_line = _primary_location(result.get("locations"), where)
    rule_id = rule_id.strip()
    text = text.strip()
    return Finding(
        fingerprint=fingerprint(rule_id, path, start_line, text),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        tools=(tool,),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int | None]:
    if locations is None or locations == []:
        return "", None
    if not isinstance(locations, list) or not isinstance(locations[0], Mapping):
        raise SarifError(f"{where}.locations must be an array of objects")
    physical = locations[0].get("physicalLocation")
    if physical is None:
        return "", None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")

    artifact = physical.get("artifactLocation", {})
    uri = artifact.get("uri", "") if isinstance(artifact, Mapping) else None
    if not isinstance(uri, str):
        raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation.uri must be a string")

    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
    start_line = region.get("startLine")
    if start_line is not None and (
        isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1
    ):
        raise SarifError(f"{where}.locations[0].physicalLocation.region.startLine must be a positive integer")
    return _normalize_path(uri), start_line


def _normalize_path(uri: str) -> str:
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return str(PurePosixPath(path)) if path else ""
