"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

Parsing fails closed: any structural problem (wrong version, missing ``runs``,
a run without ``tool.driver.name`` or ``results``, a result without
``ruleId`` or ``message.text``, an unknown ``level``) raises
:class:`SarifError` instead of silently dropping data, so a broken scanner
upload can never make a CI gate pass.

Each finding carries a content fingerprint: a SHA-256 over the rule
identifier, the normalized artifact path and the whitespace-collapsed
message.  The tool name and line number are deliberately excluded so the
fingerprint survives code that shifts lines and matches the same issue
reported by several tools.  Stdlib only.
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


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or missing required fields."""


@dataclass(frozen=True)
class Finding:
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int
    tools: tuple[str, ...]
    fingerprint: str


def content_fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        [rule_id, normalize_path(path), _collapse_whitespace(message)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a forward-slash repository-relative path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    while path.startswith("./"):
        path = path[2:]
    return path


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log (JSON text or decoded mapping) into findings.

    Findings are returned in document order.  Raises :class:`SarifError` on
    invalid JSON or invalid SARIF structure.
    """
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise SarifError("SARIF log is not valid JSON") from None
    log = _require_mapping(document, "SARIF log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log is missing a 'runs' array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def _parse_run(run: object, where: str) -> list[Finding]:
    run = _require_mapping(run, where)
    tool = _require_mapping(run.get("tool"), f"{where}.tool")
    driver = _require_mapping(tool.get("driver"), f"{where}.tool.driver")
    tool_name = _require_text(driver.get("name"), f"{where}.tool.driver.name")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    return [
        _parse_result(result, tool_name, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(result: object, tool_name: str, where: str) -> Finding:
    result = _require_mapping(result, where)
    rule_id = _require_text(result.get("ruleId"), f"{where}.ruleId")
    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _collapse_whitespace(_require_text(message.get("text"), f"{where}.message.text"))
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    path, start_line = _parse_location(result.get("locations"), where)
    return Finding(
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        tools=(tool_name,),
        fingerprint=content_fingerprint(rule_id, path, text),
    )


def _parse_location(locations: object, where: str) -> tuple[str, int]:
    """Return ``(path, start_line)`` of the primary location, or ``("", 0)``."""
    if locations is None:
        return "", 0
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", 0
    where = f"{where}.locations[0]"
    location = _require_mapping(locations[0], where)
    physical = _require_mapping(location.get("physicalLocation"), f"{where}.physicalLocation")
    where = f"{where}.physicalLocation"
    artifact = _require_mapping(physical.get("artifactLocation"), f"{where}.artifactLocation")
    path = normalize_path(_require_text(artifact.get("uri"), f"{where}.artifactLocation.uri"))
    region = physical.get("region")
    if region is None:
        return path, 0
    region = _require_mapping(region, f"{where}.region")
    start_line = region.get("startLine", 0)
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 0:
        raise SarifError(f"{where}.region.startLine must be a non-negative integer")
    return path, start_line


def _require_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())
