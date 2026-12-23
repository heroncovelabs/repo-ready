"""Strict SARIF 2.1.0 parser and finding normalizer.

``parse_sarif`` validates a SARIF log (JSON text, bytes or an already decoded
mapping) and ``normalize_sarif`` flattens every result of every run into
immutable :class:`NormalizedFinding` records carrying a stable content
fingerprint.

The parser fails closed: anything that is not a well-formed SARIF 2.1.0 log
with the run and result fields this engine relies on raises
:class:`SarifError` instead of being skipped, so a broken scanner upload can
never silently turn into "no findings".

The fingerprint is a SHA-256 over the rule id, the normalized artifact path
and the whitespace-collapsed message text.  The tool name, line numbers and
level are deliberately excluded so the same issue reported by two tools, or
shifted by unrelated edits, keeps the same fingerprint.  Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"
FINGERPRINT_PREFIX = "sarif-l23-c07/v1"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or misses required fields."""


@dataclass(frozen=True, order=True)
class NormalizedFinding:
    """One SARIF result reduced to the fields used for triage."""

    fingerprint: str
    rule_id: str
    level: str
    path: str
    start_line: int
    message: str
    tool: str

    def sort_key(self) -> tuple[Any, ...]:
        return (
            LEVELS.index(self.level),
            self.path,
            self.start_line,
            self.rule_id,
            self.fingerprint,
            self.tool,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "rule_id": self.rule_id,
            "level": self.level,
            "path": self.path,
            "start_line": self.start_line,
            "message": self.message,
            "tool": self.tool,
        }


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Decode and structurally validate a SARIF 2.1.0 log.

    Returns the decoded log.  Raises :class:`SarifError` for invalid JSON,
    a wrong ``version``, a missing or non-list ``runs`` array, a run without
    ``tool.driver.name`` or ``results``, or any result missing a message
    text or rule id (``ruleId`` or ``rule.id``).
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError(f"SARIF is not valid UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            log = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"SARIF is not valid JSON: {exc.msg}") from exc
    elif isinstance(source, Mapping):
        log = source
    else:
        raise SarifError("SARIF source must be str, bytes or a mapping")

    if not isinstance(log, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if log.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list):
        raise SarifError("SARIF log must contain a 'runs' array")
    for run_index, run in enumerate(runs):
        _validate_run(run, run_index)
    return dict(log)


def normalize_sarif(source: str | bytes | Mapping[str, Any]) -> list[NormalizedFinding]:
    """Parse ``source`` and return its results as sorted normalized findings."""
    log = parse_sarif(source)
    findings: list[NormalizedFinding] = []
    for run in log["runs"]:
        tool = run["tool"]["driver"]["name"].strip()
        rules = run["tool"]["driver"].get("rules")
        for result in run["results"]:
            findings.append(_normalize_result(result, tool, rules))
    return sorted(findings, key=NormalizedFinding.sort_key)


def normalize_path(uri: str) -> str:
    """Normalize an artifact URI to a stable repository-relative POSIX path."""
    path = uri.strip().replace("\\", "/")
    if path.startswith("file://"):
        path = path[len("file://"):]
    if path.startswith("%SRCROOT%"):
        path = path[len("%SRCROOT%"):]
    path = posixpath.normpath(path) if path else ""
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    return "" if path == "." else path


def normalize_message(text: str) -> str:
    """Collapse all whitespace runs in ``text`` to single spaces."""
    return " ".join(text.split())


def fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return the stable SHA-256 content fingerprint of a finding."""
    payload = "\x1f".join(
        (FINGERPRINT_PREFIX, rule_id.strip(), normalize_path(path), normalize_message(message))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_run(run: Any, run_index: int) -> None:
    where = f"runs[{run_index}]"
    if not isinstance(run, Mapping):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    if not isinstance(tool, Mapping):
        raise SarifError(f"{where}.tool is required")
    driver = tool.get("driver")
    if not isinstance(driver, Mapping):
        raise SarifError(f"{where}.tool.driver is required")
    name = driver.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name must be a non-empty string")
    rules = driver.get("rules")
    if rules is not None and not isinstance(rules, list):
        raise SarifError(f"{where}.tool.driver.rules must be an array")
    results = run.get("results")
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be an array")
    for result_index, result in enumerate(results):
        _validate_result(result, f"{where}.results[{result_index}]", rules)


def _validate_result(result: Any, where: str, rules: list[Any] | None) -> None:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    if not _rule_id(result, rules):
        raise SarifError(f"{where} is missing ruleId")
    message = result.get("message")
    if not isinstance(message, Mapping):
        raise SarifError(f"{where}.message is required")
    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text must be a non-empty string")
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level is invalid: {level!r}")
    locations = result.get("locations", [])
    if not isinstance(locations, list):
        raise SarifError(f"{where}.locations must be an array")
    for loc_index, location in enumerate(locations):
        if not isinstance(location, Mapping):
            raise SarifError(f"{where}.locations[{loc_index}] must be an object")
        physical = location.get("physicalLocation", {})
        if not isinstance(physical, Mapping):
            raise SarifError(f"{where}.locations[{loc_index}].physicalLocation must be an object")
        artifact = physical.get("artifactLocation", {})
        if not isinstance(artifact, Mapping):
            raise SarifError(f"{where}.locations[{loc_index}].artifactLocation must be an object")
        uri = artifact.get("uri", "")
        if not isinstance(uri, str):
            raise SarifError(f"{where}.locations[{loc_index}].artifactLocation.uri must be a string")
        region = physical.get("region", {})
        if not isinstance(region, Mapping):
            raise SarifError(f"{where}.locations[{loc_index}].region must be an object")
        start = region.get("startLine", 1)
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise SarifError(f"{where}.locations[{loc_index}].region.startLine must be >= 1")


def _rule_id(result: Mapping[str, Any], rules: list[Any] | None) -> str:
    rule_id = result.get("ruleId")
    if isinstance(rule_id, str) and rule_id.strip():
        return rule_id.strip()
    rule = result.get("rule")
    if isinstance(rule, Mapping):
        ref_id = rule.get("id")
        if isinstance(ref_id, str) and ref_id.strip():
            return ref_id.strip()
    index = result.get("ruleIndex")
    if (
        rules is not None
        and isinstance(index, int)
        and not isinstance(index, bool)
        and 0 <= index < len(rules)
        and isinstance(rules[index], Mapping)
    ):
        ref_id = rules[index].get("id")
        if isinstance(ref_id, str) and ref_id.strip():
            return ref_id.strip()
    return ""


def _normalize_result(
    result: Mapping[str, Any], tool: str, rules: list[Any] | None
) -> NormalizedFinding:
    rule_id = _rule_id(result, rules)
    message = normalize_message(result["message"]["text"])
    level = result.get("level", DEFAULT_LEVEL)
    path = ""
    start_line = 1
    locations = result.get("locations") or []
    if locations:
        physical = locations[0].get("physicalLocation", {})
        path = normalize_path(physical.get("artifactLocation", {}).get("uri", ""))
        start_line = physical.get("region", {}).get("startLine", 1)
    return NormalizedFinding(
        fingerprint=fingerprint(rule_id, path, message),
        rule_id=rule_id,
        level=level,
        path=path,
        start_line=start_line,
        message=message,
        tool=tool,
    )
