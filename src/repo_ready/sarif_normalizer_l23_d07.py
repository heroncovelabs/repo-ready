"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

Only the subset of SARIF needed for triage is read: every run must name its
tool (``tool.driver.name``) and carry a ``results`` array, and every result
must have a rule identifier (``ruleId`` or ``rule.id``) and ``message.text``.
Anything structurally invalid raises :class:`SarifError` so a CI gate built on
top of this module fails closed instead of silently passing.

A finding's fingerprint is a SHA-256 over the rule identifier, the normalized
artifact URI, the whitespace-collapsed message and either the region snippet
text or, when no snippet is present, the start line.  The tool name is left
out so the same issue reported by several tools collapses to one fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"

_WHITESPACE_RE = re.compile(r"\s+")


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """A single SARIF result reduced to the fields used for triage."""

    tool: str
    rule_id: str
    level: str
    message: str
    uri: str
    start_line: int | None
    fingerprint: str


def parse_sarif(document: str | bytes | Mapping[str, Any]) -> list[Finding]:
    """Return the findings of a SARIF 2.1.0 log given as JSON text or a mapping.

    Raises :class:`SarifError` on invalid JSON, a wrong ``version``, or any
    missing or mistyped run/result field.
    """
    if isinstance(document, (str, bytes)):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    log = _require_mapping(document, "log")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"log.version must be {SARIF_VERSION!r}")
    runs = _require_list(log.get("runs"), "log.runs")

    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, f"runs[{run_index}]"))
    return findings


def fingerprint(rule_id: str, uri: str, message: str, anchor: str | int | None) -> str:
    """Return the SHA-256 hex content fingerprint for a finding."""
    canonical = json.dumps(
        {
            "anchor": anchor,
            "message": _WHITESPACE_RE.sub(" ", message).strip(),
            "rule": rule_id,
            "uri": normalize_uri(uri),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_uri(uri: str) -> str:
    """Return ``uri`` as a POSIX path without ``file://`` or ``./`` prefixes."""
    text = uri.strip().replace("\\", "/")
    if text.startswith("file://"):
        text = text[len("file://"):]
    if not text:
        return ""
    return str(PurePosixPath(text))


def _parse_run(run: object, where: str) -> list[Finding]:
    run = _require_mapping(run, where)
    tool = _require_mapping(run.get("tool"), f"{where}.tool")
    driver = _require_mapping(tool.get("driver"), f"{where}.tool.driver")
    tool_name = _require_text(driver.get("name"), f"{where}.tool.driver.name")
    default_levels = _rule_default_levels(driver.get("rules", []), f"{where}.tool.driver.rules")
    results = _require_list(run.get("results"), f"{where}.results")
    return [
        _parse_result(result, f"{where}.results[{index}]", tool_name, default_levels)
        for index, result in enumerate(results)
    ]


def _rule_default_levels(rules: object, where: str) -> dict[str, str]:
    levels: dict[str, str] = {}
    for index, rule in enumerate(_require_list(rules, where)):
        rule = _require_mapping(rule, f"{where}[{index}]")
        rule_id = _require_text(rule.get("id"), f"{where}[{index}].id")
        config = rule.get("defaultConfiguration")
        if config is None:
            continue
        config = _require_mapping(config, f"{where}[{index}].defaultConfiguration")
        if "level" in config:
            levels[rule_id] = _require_level(config["level"], f"{where}[{index}].defaultConfiguration.level")
    return levels


def _parse_result(
    result: object, where: str, tool_name: str, default_levels: Mapping[str, str]
) -> Finding:
    result = _require_mapping(result, where)
    rule_id = result.get("ruleId")
    if rule_id is None and isinstance(result.get("rule"), Mapping):
        rule_id = result["rule"].get("id")
    rule_id = _require_text(rule_id, f"{where}.ruleId")

    message = _require_mapping(result.get("message"), f"{where}.message")
    text = _require_text(message.get("text"), f"{where}.message.text")

    if "level" in result:
        level = _require_level(result["level"], f"{where}.level")
    else:
        level = default_levels.get(rule_id, DEFAULT_LEVEL)

    uri, start_line, snippet = _primary_location(result.get("locations", []), f"{where}.locations")
    anchor = snippet if snippet is not None else start_line
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        uri=normalize_uri(uri),
        start_line=start_line,
        fingerprint=fingerprint(rule_id, uri, text, anchor),
    )


def _primary_location(locations: object, where: str) -> tuple[str, int | None, str | None]:
    locations = _require_list(locations, where)
    if not locations:
        return "", None, None
    location = _require_mapping(locations[0], f"{where}[0]")
    physical = location.get("physicalLocation")
    if physical is None:
        return "", None, None
    physical = _require_mapping(physical, f"{where}[0].physicalLocation")
    artifact = _require_mapping(
        physical.get("artifactLocation"), f"{where}[0].physicalLocation.artifactLocation"
    )
    uri = _require_text(artifact.get("uri"), f"{where}[0].physicalLocation.artifactLocation.uri")

    region = physical.get("region")
    if region is None:
        return uri, None, None
    region = _require_mapping(region, f"{where}[0].physicalLocation.region")
    start_line = region.get("startLine")
    if start_line is not None and (
        not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1
    ):
        raise SarifError(f"{where}[0].physicalLocation.region.startLine must be a positive integer")
    snippet = region.get("snippet")
    snippet_text = None
    if snippet is not None:
        snippet = _require_mapping(snippet, f"{where}[0].physicalLocation.region.snippet")
        snippet_text = _require_text(snippet.get("text"), f"{where}[0].physicalLocation.region.snippet.text")
    return uri, start_line, snippet_text


def _require_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SarifError(f"{where} must be an object")
    return value


def _require_list(value: object, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise SarifError(f"{where} must be an array")
    return value


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SarifError(f"{where} must be a non-empty string")
    return value


def _require_level(value: object, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}")
    return value
