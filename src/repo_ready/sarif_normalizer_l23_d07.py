"""SARIF 2.1.0 parsing and finding normalization.

``parse_sarif`` accepts a SARIF log (JSON text, bytes, or an already decoded
mapping) and returns one :class:`Finding` per result.  Parsing fails closed:
any structural problem, unsupported version, or missing required run/result
field raises :class:`SarifError` instead of silently dropping data.

Each finding carries a content fingerprint derived from the rule identifier,
the normalized artifact path, and the whitespace-normalized message.  The tool
name, line numbers, and level are deliberately excluded so the same issue
reported by several tools, or shifted by unrelated edits, keeps its identity.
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
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or incomplete."""


@dataclass(frozen=True)
class Finding:
    """A single normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    fingerprint: str


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log and return its normalized findings in order."""
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid SARIF JSON: {exc}") from None
    log = _mapping(document, "SARIF log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = _list(log.get("runs"), "runs")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        run = _mapping(run, where)
        tool = _mapping(run.get("tool"), f"{where}.tool")
        driver = _mapping(tool.get("driver"), f"{where}.tool.driver")
        tool_name = _text(driver.get("name"), f"{where}.tool.driver.name")
        results = _list(run.get("results"), f"{where}.results")
        for result_index, result in enumerate(results):
            findings.append(
                _parse_result(result, tool_name, f"{where}.results[{result_index}]")
            )
    return findings


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        {"message": normalize_message(message), "path": normalize_path(path), "rule": rule_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a repository-relative POSIX path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://") :]
    path = str(PurePosixPath(path)) if path else ""
    while path.startswith("./"):
        path = path[2:]
    return "" if path == "." else path


def normalize_message(message: str) -> str:
    """Collapse runs of whitespace so formatting changes do not alter identity."""
    return " ".join(message.split())


def _parse_result(result: object, tool_name: str, where: str) -> Finding:
    result = _mapping(result, where)
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _text(rule_id, f"{where}.ruleId")

    message = _mapping(result.get("message"), f"{where}.message")
    text = normalize_message(_text(message.get("text"), f"{where}.message.text"))

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    path, start_line = _primary_location(result.get("locations"), where)
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        fingerprint=fingerprint(rule_id, path, text),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int | None]:
    if locations is None:
        return "", None
    locations = _list(locations, f"{where}.locations")
    if not locations:
        return "", None
    location = _mapping(locations[0], f"{where}.locations[0]")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None
    physical = _mapping(physical, f"{where}.locations[0].physicalLocation")
    artifact = _mapping(
        physical.get("artifactLocation"),
        f"{where}.locations[0].physicalLocation.artifactLocation",
    )
    uri = _text(
        artifact.get("uri"),
        f"{where}.locations[0].physicalLocation.artifactLocation.uri",
    )
    start_line = None
    region = physical.get("region")
    if region is not None:
        region = _mapping(region, f"{where}.locations[0].physicalLocation.region")
        start_line = region.get("startLine")
        if start_line is not None and (
            not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1
        ):
            raise SarifError(
                f"{where}.locations[0].physicalLocation.region.startLine "
                "must be a positive integer"
            )
    return normalize_path(uri), start_line


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _list(value: object, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be an array")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value.strip()
