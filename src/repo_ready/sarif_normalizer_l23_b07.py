"""Strict SARIF 2.1.0 parser and finding normalizer.

``parse_sarif`` decodes a SARIF log (text, bytes or an already decoded
mapping) and validates its top-level structure.  ``normalize_sarif`` turns
every result of every run into a flat, hashable :class:`NormalizedFinding`
carrying a stable content fingerprint.

The parser fails closed: anything that is not a well-formed SARIF 2.1.0 log,
or any run/result missing a field the triage engine relies on, raises
:class:`SarifError` instead of being skipped, so a broken scanner upload can
never silently pass a CI gate.

Fingerprints hash the rule id, the normalized artifact path and the
whitespace-collapsed message text.  They deliberately ignore the tool name,
the severity level and the line number so a finding keeps its identity when
code moves, when its severity is retuned, and when several tools report it.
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
FINGERPRINT_VERSION = "sarif-triage-v1"


class SarifError(ValueError):
    """Raised when a SARIF log is malformed or misses required fields."""


@dataclass(frozen=True, order=True)
class NormalizedFinding:
    """One SARIF result flattened into the fields the triage engine uses."""

    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    start_line: int | None
    tools: tuple[str, ...]

    @property
    def dedup_key(self) -> tuple[str, int]:
        """Identity used to collapse duplicate reports across tools."""
        return (self.fingerprint, self.start_line or 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "path": self.path,
            "start_line": self.start_line,
            "tools": list(self.tools),
        }


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Decode and structurally validate a SARIF 2.1.0 log.

    Accepts JSON text, UTF-8 bytes or a decoded mapping.  Raises
    :class:`SarifError` on invalid JSON, a wrong ``version``, or a missing or
    non-list ``runs`` member.
    """
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError(f"SARIF log is not valid UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            log = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"SARIF log is not valid JSON: {exc.msg}") from exc
    elif isinstance(source, Mapping):
        log = source
    else:
        raise SarifError("SARIF log must be JSON text, bytes or a mapping")

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    version = log.get("version")
    if version != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version {version!r}; expected {SARIF_VERSION!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log 'runs' must be a list")
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise SarifError(f"runs[{index}] must be an object")
    return dict(log)


def normalize_sarif(source: str | bytes | Mapping[str, Any]) -> list[NormalizedFinding]:
    """Parse ``source`` and return its findings sorted deterministically."""
    log = parse_sarif(source)
    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(log["runs"]):
        findings.extend(_normalize_run(run, f"runs[{run_index}]"))
    return sorted(findings, key=sort_key)


def sort_key(finding: NormalizedFinding) -> tuple[Any, ...]:
    """Most severe first, then path, line, rule, message and tools."""
    return (
        LEVELS.index(finding.level),
        finding.path,
        finding.start_line or 0,
        finding.rule_id,
        finding.message,
        finding.tools,
    )


def compute_fingerprint(rule_id: str, path: str, message: str) -> str:
    """Stable sha256 over rule id, normalized path and normalized message."""
    payload = "\x1f".join(
        (FINGERPRINT_VERSION, rule_id.strip(), normalize_path(path), normalize_message(message))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_message(message: str) -> str:
    return " ".join(message.split())


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI into a forward-slash relative path."""
    path = uri.strip().replace("\\", "/")
    if path.lower().startswith("file://"):
        path = path[len("file://"):]
    while path.startswith("./"):
        path = path[2:]
    while "//" in path:
        path = path.replace("//", "/")
    return path


def _normalize_run(run: Mapping[str, Any], where: str) -> list[NormalizedFinding]:
    tool = run.get("tool")
    if not isinstance(tool, Mapping):
        raise SarifError(f"{where}.tool must be an object")
    driver = tool.get("driver")
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool.driver must be an object")
    tool_name = driver.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise SarifError(f"{where}.tool.driver.name must be a non-empty string")
    tool_name = tool_name.strip()

    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.tool.driver.rules must be a list")
    rule_levels: dict[str, str] = {}
    rule_ids_by_index: list[str | None] = []
    for rule_index, rule in enumerate(rules):
        rule_where = f"{where}.tool.driver.rules[{rule_index}]"
        if not isinstance(rule, Mapping):
            raise SarifError(f"{rule_where} must be an object")
        rid = rule.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise SarifError(f"{rule_where}.id must be a non-empty string")
        rule_ids_by_index.append(rid.strip())
        config = rule.get("defaultConfiguration")
        if config is not None:
            if not isinstance(config, Mapping):
                raise SarifError(f"{rule_where}.defaultConfiguration must be an object")
            if "level" in config:
                rule_levels[rid.strip()] = _check_level(config["level"], f"{rule_where}.defaultConfiguration.level")

    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be a list")
    return [
        _normalize_result(result, f"{where}.results[{i}]", tool_name, rule_ids_by_index, rule_levels)
        for i, result in enumerate(results)
    ]


def _normalize_result(
    result: Any,
    where: str,
    tool_name: str,
    rule_ids_by_index: list[str | None],
    rule_levels: Mapping[str, str],
) -> NormalizedFinding:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")

    rule_id = _result_rule_id(result, where, rule_ids_by_index)

    message = result.get("message")
    if not isinstance(message, Mapping):
        raise SarifError(f"{where}.message must be an object")
    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text must be a non-empty string")
    text = normalize_message(text)

    if "level" in result:
        level = _check_level(result["level"], f"{where}.level")
    else:
        level = rule_levels.get(rule_id, DEFAULT_LEVEL)

    path, start_line = _result_location(result, where)
    return NormalizedFinding(
        fingerprint=compute_fingerprint(rule_id, path, text),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        start_line=start_line,
        tools=(tool_name,),
    )


def _result_rule_id(result: Mapping[str, Any], where: str, rule_ids_by_index: list[str | None]) -> str:
    rule_id = result.get("ruleId")
    if rule_id is not None:
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise SarifError(f"{where}.ruleId must be a non-empty string")
        return rule_id.strip()
    rule_ref = result.get("rule")
    if isinstance(rule_ref, Mapping):
        ref_id = rule_ref.get("id")
        if isinstance(ref_id, str) and ref_id.strip():
            return ref_id.strip()
        ref_index = rule_ref.get("index")
        if isinstance(ref_index, int) and not isinstance(ref_index, bool):
            if 0 <= ref_index < len(rule_ids_by_index) and rule_ids_by_index[ref_index]:
                return str(rule_ids_by_index[ref_index])
            raise SarifError(f"{where}.rule.index {ref_index} does not reference a rule")
    rule_index = result.get("ruleIndex")
    if isinstance(rule_index, int) and not isinstance(rule_index, bool):
        if 0 <= rule_index < len(rule_ids_by_index) and rule_ids_by_index[rule_index]:
            return str(rule_ids_by_index[rule_index])
        raise SarifError(f"{where}.ruleIndex {rule_index} does not reference a rule")
    raise SarifError(f"{where} is missing ruleId")


def _result_location(result: Mapping[str, Any], where: str) -> tuple[str, int | None]:
    locations = result.get("locations")
    if locations is None:
        return "", None
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be a list")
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
    artifact = physical.get("artifactLocation")
    path = ""
    if artifact is not None:
        if not isinstance(artifact, Mapping):
            raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation must be an object")
        uri = artifact.get("uri")
        if uri is not None:
            if not isinstance(uri, str):
                raise SarifError(f"{where}.locations[0].physicalLocation.artifactLocation.uri must be a string")
            path = normalize_path(uri)
    start_line: int | None = None
    region = physical.get("region")
    if region is not None:
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}.locations[0].physicalLocation.region must be an object")
        if "startLine" in region:
            value = region["startLine"]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SarifError(f"{where}.locations[0].physicalLocation.region.startLine must be a positive integer")
            start_line = value
    return path, start_line


def _check_level(value: Any, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}; got {value!r}")
    return str(value)
