"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

Pure standard library.  :func:`parse_sarif` accepts a JSON string, bytes or an
already-decoded mapping and returns a sorted tuple of :class:`Finding` objects,
one per SARIF result.  Each finding carries a content fingerprint: a SHA-256
over the tool name, rule id, normalized level, message, repository path and
start line, so the same defect reported by a re-run gets the same fingerprint.

Malformed input fails closed: :class:`SarifError` is raised for invalid JSON,
a wrong ``version``, a missing or empty ``runs`` list, a run without a tool
driver name, or a result without a rule id and message.  Results are returned
sorted by ``(tool, path, line, rule_id, level, message)`` so identical logs
always yield identical output.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["LEVELS", "Finding", "SarifError", "normalize_level", "parse_sarif"]

SARIF_VERSION = "2.1.0"
LEVELS: tuple[str, ...] = ("error", "warning", "note")
_DEFAULT_LEVEL = "warning"
_LEVEL_ALIASES = {"error": "error", "warning": "warning", "note": "note", "none": "note"}


class SarifError(ValueError):
    """Raised when a SARIF document is malformed."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_level(value: Any) -> str:
    """Map a SARIF ``level`` onto ``error``/``warning``/``note``.

    Missing levels default to ``warning``; ``none`` maps to ``note``.
    Unknown strings raise :class:`SarifError`.
    """
    if value is None:
        return _DEFAULT_LEVEL
    if not isinstance(value, str):
        raise SarifError("result level must be a string")
    key = value.strip().lower()
    if key not in _LEVEL_ALIASES:
        raise SarifError(f"unknown SARIF level {value!r}")
    return _LEVEL_ALIASES[key]


def _require_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value.strip()


def _require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be a list")
    return value


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _location(result: Mapping[str, Any]) -> tuple[str, int]:
    """Return ``(path, start_line)``; both are empty/0 when the result has no location."""
    locations = result.get("locations")
    if locations is None:
        return "", 0
    first = _require_mapping(_require_list(locations, "locations")[0] if locations else {}, "location")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", 0
    physical = _require_mapping(physical, "physicalLocation")
    artifact = physical.get("artifactLocation")
    path = ""
    if artifact is not None:
        uri = _require_mapping(artifact, "artifactLocation").get("uri")
        path = uri.strip().replace("\\", "/") if isinstance(uri, str) else ""
    region = physical.get("region")
    line = 0
    if region is not None:
        raw_line = _require_mapping(region, "region").get("startLine")
        if raw_line is not None:
            if isinstance(raw_line, bool) or not isinstance(raw_line, int) or raw_line < 0:
                raise SarifError("region.startLine must be a non-negative integer")
            line = raw_line
    return path, line


def _fingerprint(tool: str, rule_id: str, level: str, message: str, path: str, line: int) -> str:
    payload = "\x1f".join((tool, rule_id, level, message, path, str(line)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tool_name(run: Mapping[str, Any]) -> str:
    tool = _require_mapping(run.get("tool"), "run.tool")
    driver = _require_mapping(tool.get("driver"), "run.tool.driver")
    return _require_text(driver.get("name"), "run.tool.driver.name")


def _parse_result(result: Any, tool: str) -> Finding:
    item = _require_mapping(result, "result")
    rule_id = item.get("ruleId")
    if rule_id is None:
        rule = item.get("rule")
        if isinstance(rule, Mapping):
            rule_id = rule.get("id")
    rule_id = _require_text(rule_id, "result.ruleId")
    message_obj = _require_mapping(item.get("message"), "result.message")
    message = _require_text(message_obj.get("text"), "result.message.text")
    level = normalize_level(item.get("level"))
    path, line = _location(item)
    return Finding(
        tool=tool,
        rule_id=rule_id,
        level=level,
        message=message,
        path=path,
        line=line,
        fingerprint=_fingerprint(tool, rule_id, level, message, path, line),
    )


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> tuple[Finding, ...]:
    """Return the normalized findings of one SARIF 2.1.0 log.

    ``source`` may be JSON text, JSON bytes or an already-decoded mapping.
    Raises :class:`SarifError` for any malformed structure and ``TypeError``
    for unsupported source types.  The result is sorted by
    ``(tool, path, line, rule_id, level, message)``.
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError(f"SARIF input is not UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            log = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"invalid SARIF JSON: {exc.msg}") from exc
    elif isinstance(source, Mapping):
        log = source
    else:
        raise TypeError("SARIF source must be str, bytes or a mapping")

    log = _require_mapping(log, "SARIF log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"SARIF version must be {SARIF_VERSION!r}")
    runs = _require_list(log.get("runs"), "runs")
    if not runs:
        raise SarifError("runs must not be empty")

    findings: list[Finding] = []
    for run_index, raw_run in enumerate(runs):
        run = _require_mapping(raw_run, f"runs[{run_index}]")
        tool = _tool_name(run)
        results = run.get("results", [])
        for result in _require_list(results, f"runs[{run_index}].results"):
            findings.append(_parse_result(result, tool))
    return tuple(
        sorted(findings, key=lambda f: (f.tool, f.path, f.line, f.rule_id, f.level, f.message))
    )
