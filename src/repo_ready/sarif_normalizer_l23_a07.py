"""Deterministic SARIF 2.1.0 parsing and finding normalization (stdlib only).

``parse_sarif`` accepts a SARIF log as JSON text or an already-decoded mapping
and returns a tuple of :class:`NormalizedFinding` records, one per result.
Structural problems (wrong version, missing ``runs``/``results``, results
without ``ruleId`` or ``message.text``, ...) raise :class:`SarifError`: the
module fails closed instead of silently dropping data.

Each finding gets a content fingerprint: a SHA-256 over the tool name, rule id,
level, message and the repository-relative artifact URI and start line.  It is
independent of result ordering and of the absolute host path, so the same
defect reported by the same tool yields the same fingerprint on every machine.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LEVELS",
    "NormalizedFinding",
    "SarifError",
    "fingerprint_for",
    "normalize_level",
    "parse_sarif",
]

SARIF_VERSION = "2.1.0"
#: Levels accepted by SARIF; ``none`` is kept but ranks lowest.
LEVELS: tuple[str, ...] = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or missing required fields."""


@dataclass(frozen=True)
class NormalizedFinding:
    """One SARIF result flattened into comparable, sortable fields."""

    tool: str
    rule_id: str
    level: str
    message: str
    uri: str
    line: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "uri": self.uri,
            "line": self.line,
            "fingerprint": self.fingerprint,
        }


def normalize_level(value: Any) -> str:
    """Return the lower-case SARIF level for ``value``.

    A missing level falls back to ``warning`` (SARIF default).  Any other
    value must be one of :data:`LEVELS`, otherwise :class:`SarifError` is raised.
    """
    if value is None:
        return DEFAULT_LEVEL
    if not isinstance(value, str) or value.strip().lower() not in LEVELS:
        raise SarifError(f"invalid level: {value!r}")
    return value.strip().lower()


def fingerprint_for(tool: str, rule_id: str, level: str, message: str, uri: str, line: int) -> str:
    """Return a stable hex SHA-256 fingerprint for the given finding content."""
    payload = "\0".join((tool, rule_id, level, message, uri, str(line)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value.strip()


def _require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be an array")
    return value


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _tool_name(run: Mapping[str, Any], index: int) -> str:
    tool = _require_mapping(run.get("tool"), f"runs[{index}].tool")
    driver = _require_mapping(tool.get("driver"), f"runs[{index}].tool.driver")
    return _require_text(driver.get("name"), f"runs[{index}].tool.driver.name")


def _location(result: Mapping[str, Any], where: str) -> tuple[str, int]:
    """Return ``(uri, line)`` from the first location; empty uri and line 0 if absent."""
    locations = result.get("locations")
    if locations is None:
        return "", 0
    locations = _require_list(locations, f"{where}.locations")
    if not locations:
        return "", 0
    first = _require_mapping(locations[0], f"{where}.locations[0]")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", 0
    physical = _require_mapping(physical, f"{where}.physicalLocation")
    artifact = physical.get("artifactLocation")
    uri = ""
    if artifact is not None:
        uri = _require_text(_require_mapping(artifact, f"{where}.artifactLocation").get("uri"),
                            f"{where}.artifactLocation.uri").replace("\\", "/")
    region = physical.get("region")
    line = 0
    if region is not None:
        raw_line = _require_mapping(region, f"{where}.region").get("startLine", 0)
        if isinstance(raw_line, bool) or not isinstance(raw_line, int) or raw_line < 0:
            raise SarifError(f"{where}.region.startLine must be a non-negative integer")
        line = raw_line
    return uri, line


def _normalize_result(result: Any, tool: str, run_index: int, index: int) -> NormalizedFinding:
    where = f"runs[{run_index}].results[{index}]"
    item = _require_mapping(result, where)
    rule_id = _require_text(item.get("ruleId"), f"{where}.ruleId")
    message = _require_text(_require_mapping(item.get("message"), f"{where}.message").get("text"),
                            f"{where}.message.text")
    level = normalize_level(item.get("level"))
    uri, line = _location(item, where)
    return NormalizedFinding(
        tool=tool,
        rule_id=rule_id,
        level=level,
        message=message,
        uri=uri,
        line=line,
        fingerprint=fingerprint_for(tool, rule_id, level, message, uri, line),
    )


def parse_sarif(document: Any) -> tuple[NormalizedFinding, ...]:
    """Parse a SARIF 2.1.0 log (JSON text or decoded mapping) into findings.

    Results are returned sorted by ``(uri, line, rule_id, level, message,
    fingerprint)`` so equal logs always yield equal tuples.

    Raises:
        SarifError: on invalid JSON, a wrong ``version``, or any missing or
            malformed ``runs``, ``tool.driver.name``, ``results``, ``ruleId``,
            ``message.text``, ``level`` or ``region.startLine`` field.
    """
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (ValueError, TypeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    log = _require_mapping(document, "log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"version must be {SARIF_VERSION!r}")
    runs = _require_list(log.get("runs"), "runs")
    if not runs:
        raise SarifError("runs must contain at least one run")
    findings: list[NormalizedFinding] = []
    for run_index, raw_run in enumerate(runs):
        run = _require_mapping(raw_run, f"runs[{run_index}]")
        tool = _tool_name(run, run_index)
        results = _require_list(run.get("results", []), f"runs[{run_index}].results")
        for index, result in enumerate(results):
            findings.append(_normalize_result(result, tool, run_index, index))
    findings.sort(key=lambda f: (f.uri, f.line, f.rule_id, f.level, f.message, f.fingerprint))
    return tuple(findings)
