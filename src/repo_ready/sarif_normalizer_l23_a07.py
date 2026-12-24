"""Parse SARIF 2.1.0 documents into normalized, fingerprinted findings.

Every result of every run becomes a :class:`Finding` carrying the tool name,
rule identifier, effective level, whitespace-collapsed message, normalized
repository-relative path and start line.  The content fingerprint is a
SHA-256 over the rule identifier, path and message only: line numbers are
excluded so unrelated edits that shift code keep a finding's identity, and the
tool name is excluded so identical findings reported by several tools can be
deduplicated.

Parsing fails closed: any structural problem, including a missing required
run or result field, raises :class:`SarifError` naming the offending location
in the document.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note", "none")
DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed; callers must fail closed."""


@dataclass(frozen=True)
class Finding:
    fingerprint: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int | None
    tools: tuple[str, ...]


def content_fingerprint(rule_id: str, path: str, message: str) -> str:
    """Return a stable SHA-256 hex fingerprint for a finding's content."""
    canonical = json.dumps(
        [rule_id, normalize_path(path), normalize_message(message)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_path(uri: str) -> str:
    """Return ``uri`` as a POSIX-style relative path without ``file://`` or ``./``."""
    path = unquote(uri.removeprefix("file://")).replace("\\", "/")
    if not path:
        return ""
    return posixpath.normpath(path).removeprefix("./")


def normalize_message(text: str) -> str:
    return " ".join(text.split())


def finding_sort_key(finding: Finding) -> tuple[Any, ...]:
    return (
        finding.path,
        finding.line or 0,
        finding.rule_id,
        finding.message,
        finding.tools,
        finding.level,
    )


def parse_sarif(text: str | bytes) -> dict[str, Any]:
    """Decode SARIF JSON text and validate its top-level structure."""
    try:
        document = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SarifError(f"document is not valid JSON: {exc}") from None
    _validate_header(document)
    return document


def load_sarif(text: str | bytes) -> list[Finding]:
    """Parse SARIF JSON text and return its normalized findings."""
    return normalize_sarif(parse_sarif(text))


def normalize_sarif(document: object) -> list[Finding]:
    """Return the findings of every run in ``document``, deterministically sorted."""
    runs = _validate_header(document)
    findings: list[Finding] = []
    for index, run in enumerate(runs):
        findings.extend(_normalize_run(run, f"runs[{index}]"))
    return sorted(findings, key=finding_sort_key)


def _validate_header(document: object) -> list[Any]:
    document = _mapping(document, "document")
    if document.get("version") != SARIF_VERSION:
        raise SarifError(f"document.version must be {SARIF_VERSION!r}")
    return _list(document.get("runs"), "runs")


def _normalize_run(run: object, where: str) -> list[Finding]:
    run = _mapping(run, where)
    tool = _mapping(run.get("tool"), f"{where}.tool")
    driver = _mapping(tool.get("driver"), f"{where}.tool.driver")
    tool_name = _text(driver.get("name"), f"{where}.tool.driver.name")
    rules = _rules(driver.get("rules", []), f"{where}.tool.driver.rules")
    results = _list(run.get("results"), f"{where}.results")
    return [
        _normalize_result(result, f"{where}.results[{index}]", tool_name, rules)
        for index, result in enumerate(results)
    ]


def _rules(value: object, where: str) -> list[tuple[str, str | None]]:
    """Return ``(rule_id, default_level)`` for each rule descriptor."""
    rules = []
    for index, rule in enumerate(_list(value, where)):
        rule = _mapping(rule, f"{where}[{index}]")
        rule_id = _text(rule.get("id"), f"{where}[{index}].id")
        config = _mapping(
            rule.get("defaultConfiguration", {}), f"{where}[{index}].defaultConfiguration"
        )
        level = config.get("level")
        if level is not None:
            level = _level(level, f"{where}[{index}].defaultConfiguration.level")
        rules.append((rule_id, level))
    return rules


def _normalize_result(
    result: object, where: str, tool_name: str, rules: list[tuple[str, str | None]]
) -> Finding:
    result = _mapping(result, where)
    rule_id, default_level = _resolve_rule(result, where, rules)
    message = _mapping(result.get("message"), f"{where}.message")
    text = normalize_message(_text(message.get("text"), f"{where}.message.text"))
    if "level" in result:
        level = _level(result["level"], f"{where}.level")
    else:
        level = default_level or DEFAULT_LEVEL
    path, line = _location(result.get("locations", []), f"{where}.locations")
    return Finding(
        fingerprint=content_fingerprint(rule_id, path, text),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        line=line,
        tools=(tool_name,),
    )


def _resolve_rule(
    result: Mapping[str, Any], where: str, rules: list[tuple[str, str | None]]
) -> tuple[str, str | None]:
    defaults = dict(rules)
    if "ruleId" in result:
        rule_id = _text(result["ruleId"], f"{where}.ruleId")
        return rule_id, defaults.get(rule_id)
    if "rule" in result:
        rule = _mapping(result["rule"], f"{where}.rule")
        if "id" in rule:
            rule_id = _text(rule["id"], f"{where}.rule.id")
            return rule_id, defaults.get(rule_id)
    if "ruleIndex" in result:
        index = result["ruleIndex"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(rules):
            raise SarifError(f"{where}.ruleIndex does not reference a rule")
        return rules[index]
    raise SarifError(f"{where} is missing required field ruleId")


def _location(value: object, where: str) -> tuple[str, int | None]:
    locations = _list(value, where)
    if not locations:
        return "", None
    location = _mapping(locations[0], f"{where}[0]")
    if "physicalLocation" not in location:
        return "", None
    physical = _mapping(location["physicalLocation"], f"{where}[0].physicalLocation")
    artifact = _mapping(
        physical.get("artifactLocation"), f"{where}[0].physicalLocation.artifactLocation"
    )
    path = normalize_path(
        _text(artifact.get("uri"), f"{where}[0].physicalLocation.artifactLocation.uri")
    )
    if "region" not in physical:
        return path, None
    region = _mapping(physical["region"], f"{where}[0].physicalLocation.region")
    line = region.get("startLine")
    if line is None:
        return path, None
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise SarifError(f"{where}[0].physicalLocation.region.startLine must be a positive integer")
    return path, line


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
    return value


def _level(value: object, where: str) -> str:
    if value not in LEVELS:
        raise SarifError(f"{where} must be one of {', '.join(LEVELS)}")
    return value
