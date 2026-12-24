"""SARIF 2.1.0 parsing, finding normalization and multi-tool merging.

``parse_sarif`` accepts a SARIF log as JSON text, UTF-8 bytes or an already
decoded mapping and returns one :class:`Finding` per result.  Malformed
structure fails closed with :class:`SarifError`: a missing or wrong
``version``, an empty or missing ``runs`` array, a run without
``tool.driver.name``, and a result without ``ruleId`` or ``message.text``
are all rejected, as are unknown levels and invalid ``startLine`` values.

Each finding gets a content fingerprint, the SHA-256 of its rule id, its
repository path and its message.  Line numbers and tool names are excluded,
so the same problem reported by two tools, or on a shifted line, shares one
fingerprint.  ``merge_findings`` collapses findings by fingerprint, keeps the
most severe level and the earliest line, and lists the reporting tools.
Output order is deterministic.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"
_LEVEL_RANK = {"none": 0, "note": 1, "warning": 2, "error": 3}


class SarifError(ValueError):
    """Raised when SARIF input is malformed or missing required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result."""

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int | None
    fingerprint: str


@dataclass(frozen=True)
class MergedFinding:
    """A deduplicated finding reported by one or more tools."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int | None
    tools: tuple[str, ...]


def fingerprint_of(rule_id: str, path: str, message: str) -> str:
    """Return the stable SHA-256 hex fingerprint for a finding's content."""
    payload = "\0".join((rule_id, path, message)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Parse a SARIF 2.1.0 log and return its findings in input order.

    ``source`` may be JSON text, UTF-8 bytes or a decoded mapping.  Raises
    :class:`SarifError` for invalid JSON, a wrong version, missing or empty
    ``runs``, and any malformed run or result.  Raises ``TypeError`` for an
    unsupported source type.
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError("SARIF input is not valid UTF-8") from exc
    if isinstance(source, str):
        try:
            log: Any = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"SARIF input is not valid JSON: {exc.msg}") from exc
    elif isinstance(source, Mapping):
        log = source
    else:
        raise TypeError("SARIF source must be a string, bytes or mapping")

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log must contain a non-empty 'runs' array")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = run.get("tool")
        driver = tool.get("driver") if isinstance(tool, Mapping) else None
        if not isinstance(driver, Mapping):
            raise SarifError(f"{where}.tool.driver is required")
        tool_name = driver.get("name")
        if not _nonempty_str(tool_name):
            raise SarifError(f"{where}.tool.driver.name is required")
        results = run.get("results", [])
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be an array")
        for result_index, result in enumerate(results):
            findings.append(
                _finding_from(
                    tool_name.strip(), result, f"{where}.results[{result_index}]"
                )
            )
    return findings


def merge_findings(findings: Iterable[Finding]) -> list[MergedFinding]:
    """Deduplicate findings by fingerprint across tools.

    Each group keeps the most severe level, the smallest known line, and the
    sorted unique tool names.  Result order is by path, line, rule id and
    fingerprint.  Raises ``TypeError`` for items that are not :class:`Finding`.
    """
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        if not isinstance(finding, Finding):
            raise TypeError("findings must contain Finding objects")
        groups.setdefault(finding.fingerprint, []).append(finding)

    merged: list[MergedFinding] = []
    for fingerprint, group in groups.items():
        first = group[0]
        level = max((f.level for f in group), key=lambda lvl: _LEVEL_RANK[lvl])
        lines = [f.line for f in group if f.line is not None]
        merged.append(
            MergedFinding(
                fingerprint=fingerprint,
                rule_id=first.rule_id,
                level=level,
                message=first.message,
                path=first.path,
                line=min(lines) if lines else None,
                tools=tuple(sorted({f.tool for f in group})),
            )
        )
    merged.sort(
        key=lambda m: (m.path, m.line is None, m.line or 0, m.rule_id, m.fingerprint)
    )
    return merged


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _finding_from(tool: str, result: Any, where: str) -> Finding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if not _nonempty_str(rule_id):
        raise SarifError(f"{where}.ruleId is required")
    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not _nonempty_str(text):
        raise SarifError(f"{where}.message.text is required")
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level is not a SARIF level")
    path, line = _location(result.get("locations"), where)
    rule = rule_id.strip()
    body = text.strip()
    return Finding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=body,
        path=path,
        line=line,
        fingerprint=fingerprint_of(rule, path, body),
    )


def _location(locations: Any, where: str) -> tuple[str, int | None]:
    """Return ``(path, line)`` from the first location, or ``("", None)``."""
    if locations is None:
        return "", None
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", None
    first = locations[0]
    if not isinstance(first, Mapping):
        raise SarifError(f"{where}.locations[0] must be an object")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")

    path = ""
    artifact = physical.get("artifactLocation")
    if artifact is not None:
        if not isinstance(artifact, Mapping):
            raise SarifError(f"{where}.artifactLocation must be an object")
        uri = artifact.get("uri")
        if uri is not None:
            if not isinstance(uri, str):
                raise SarifError(f"{where}.artifactLocation.uri must be a string")
            path = uri.strip().replace("\\", "/")

    line: int | None = None
    region = physical.get("region")
    if region is not None:
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}.region must be an object")
        start = region.get("startLine")
        if start is not None:
            if isinstance(start, bool) or not isinstance(start, int) or start < 1:
                raise SarifError(f"{where}.region.startLine must be a positive integer")
            line = start
    return path, line
