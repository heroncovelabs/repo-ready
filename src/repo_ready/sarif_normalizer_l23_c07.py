"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

``parse_sarif`` accepts a SARIF log as JSON text/bytes or an already decoded
mapping and returns one :class:`NormalizedFinding` per result, sorted so equal
logs always yield equal lists.  Parsing fails closed: any structural problem
(wrong version, missing ``runs``/``tool.driver.name``/``results``, a result
without a rule id or message text, an unknown level, a malformed location)
raises :class:`SarifError` instead of silently dropping data, so a broken
scanner upload can never make a CI gate pass.

The content fingerprint covers the rule id, the normalized artifact URI and
the whitespace-collapsed message.  Tool name, line and column are excluded so
the same issue reported by several tools, or shifted by unrelated edits, keeps
the same fingerprint.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

SARIF_VERSION = "2.1.0"
# Most severe first; "none" results are kept but never counted by the gate.
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"
_SRCROOT_PREFIXES = ("file://", "%SRCROOT%/")


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True, order=True)
class NormalizedFinding:
    """A single SARIF result reduced to the fields the gate needs.

    ``start_line`` is 0 when the result has no location or region.
    """

    fingerprint: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int
    tools: tuple[str, ...]


def content_fingerprint(rule_id: str, uri: str, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        [rule_id, normalize_uri(uri), " ".join(message.split())],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_uri(uri: str) -> str:
    """Return ``uri`` as a POSIX relative path without scheme or ``./`` noise."""
    text = uri.strip().replace("\\", "/")
    for prefix in _SRCROOT_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if not text:
        return ""
    normalized = str(PurePosixPath(text))
    return "" if normalized == "." else normalized


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> list[NormalizedFinding]:
    """Parse a SARIF 2.1.0 log and return its findings sorted deterministically.

    Raises :class:`SarifError` for invalid JSON or any invalid structure.
    """
    log = _load(source)
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")

    findings: list[NormalizedFinding] = []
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
    return sorted(findings)


def _load(source: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SarifError("SARIF log is not valid JSON") from exc
    if not isinstance(source, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    return source


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name must be a non-empty string")
    return name.strip()


def _normalize_result(result: object, tool: str, where: str) -> NormalizedFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId must be a non-empty string")

    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text must be a non-empty string")

    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")

    uri, start_line = _primary_location(result.get("locations", []), where)
    rule_id = rule_id.strip()
    text = " ".join(text.split())
    return NormalizedFinding(
        fingerprint=content_fingerprint(rule_id, uri, text),
        rule_id=rule_id,
        level=level,
        message=text,
        uri=uri,
        start_line=start_line,
        tools=(tool,),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int]:
    """Return ``(uri, start_line)`` of the first location, or ``("", 0)``."""
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    if not locations:
        return "", 0
    location = locations[0]
    physical = location.get("physicalLocation") if isinstance(location, Mapping) else None
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")
    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    if not isinstance(uri, str) or not normalize_uri(uri):
        raise SarifError(f"{where}.locations[0] artifactLocation.uri must be a non-empty string")

    region = physical.get("region", {})
    if not isinstance(region, Mapping):
        raise SarifError(f"{where}.locations[0] region must be an object")
    if "startLine" not in region:
        return normalize_uri(uri), 0
    start_line = region["startLine"]
    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        raise SarifError(f"{where}.locations[0] region.startLine must be a positive integer")
    return normalize_uri(uri), start_line
