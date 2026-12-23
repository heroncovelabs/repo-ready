"""SARIF 2.1.0 parsing, finding normalization, fingerprints and multi-tool merge.

``parse_sarif`` validates the log structure and fails closed with
:class:`SarifError` on malformed JSON, a wrong ``version``, an empty or missing
``runs`` array, a run without ``tool.driver.name``, or a result without
``ruleId`` / ``message.text``.  ``normalize_sarif`` converts every result into a
:class:`NormalizedFinding`.  Results with level ``none`` are informational and
are dropped.

A finding's fingerprint is a SHA-256 over its rule id, repository path, start
line and message only, so the same issue reported by several tools yields the
same fingerprint.  ``merge_findings`` collapses findings that share a
fingerprint, keeping the most severe level and the sorted set of tools.  Output
is always sorted, so equal inputs give equal results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

SARIF_VERSION = "2.1.0"
LEVELS = ("error", "warning", "note")
DEFAULT_LEVEL = "warning"
_NONE_LEVEL = "none"
LEVEL_RANK = {"error": 0, "warning": 1, "note": 2}


class SarifError(ValueError):
    """Raised when SARIF input is malformed or missing required fields."""


@dataclass(frozen=True)
class NormalizedFinding:
    """One SARIF result in tool-independent form."""

    tools: tuple[str, ...]
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    fingerprint: str


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    """Return the SARIF log as a dict after validating its top-level structure.

    Accepts JSON text, UTF-8 bytes or an already-decoded mapping.  Raises
    :class:`SarifError` for anything that is not a SARIF 2.1.0 log object with a
    non-empty ``runs`` array.
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError("SARIF input is not valid UTF-8") from exc
    if isinstance(source, str):
        try:
            data: Any = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"SARIF input is not valid JSON: {exc.msg}") from exc
    elif isinstance(source, Mapping):
        data = source
    else:
        raise SarifError("SARIF input must be JSON text, bytes or a mapping")
    if not isinstance(data, Mapping):
        raise SarifError("SARIF log must be a JSON object")
    if data.get("version") != SARIF_VERSION:
        raise SarifError(f"unsupported SARIF version; expected {SARIF_VERSION}")
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log must contain a non-empty 'runs' array")
    return dict(data)


def normalize_sarif(source: str | bytes | Mapping[str, Any]) -> tuple[NormalizedFinding, ...]:
    """Parse ``source`` and return its results as sorted, unmerged findings.

    Fails closed with :class:`SarifError` when any run or result is missing a
    required field or has an invalid value.
    """
    log = parse_sarif(source)
    findings: list[NormalizedFinding] = []
    for run_index, run in enumerate(log["runs"]):
        where = f"runs[{run_index}]"
        if not isinstance(run, Mapping):
            raise SarifError(f"{where} must be an object")
        tool = _tool_name(run, where)
        defaults = _rule_default_levels(run, where)
        results = run.get("results")
        if not isinstance(results, list):
            raise SarifError(f"{where}.results must be an array")
        for result_index, result in enumerate(results):
            finding = _normalize_result(
                result, tool, defaults, f"{where}.results[{result_index}]"
            )
            if finding is not None:
                findings.append(finding)
    return tuple(sorted(findings, key=_sort_key))


def merge_findings(findings: Iterable[NormalizedFinding]) -> tuple[NormalizedFinding, ...]:
    """Collapse findings sharing a fingerprint into one finding per fingerprint.

    The merged level is the most severe level seen (``error`` > ``warning`` >
    ``note``) and ``tools`` lists every reporting tool, sorted.  Raises
    :class:`SarifError` for items that are not :class:`NormalizedFinding`.
    """
    groups: dict[str, list[NormalizedFinding]] = {}
    for item in findings:
        if not isinstance(item, NormalizedFinding):
            raise SarifError("merge_findings expects NormalizedFinding items")
        groups.setdefault(item.fingerprint, []).append(item)
    merged: list[NormalizedFinding] = []
    for group in groups.values():
        first = min(group, key=_sort_key)
        level = min((item.level for item in group), key=LEVEL_RANK.__getitem__)
        tools = tuple(sorted({tool for item in group for tool in item.tools}))
        merged.append(
            NormalizedFinding(
                tools=tools,
                rule_id=first.rule_id,
                level=level,
                message=first.message,
                path=first.path,
                line=first.line,
                fingerprint=first.fingerprint,
            )
        )
    return tuple(sorted(merged, key=_sort_key))


def _sort_key(item: NormalizedFinding) -> tuple[Any, ...]:
    return (
        item.path,
        item.line,
        item.rule_id,
        LEVEL_RANK[item.level],
        item.message,
        item.fingerprint,
    )


def _tool_name(run: Mapping[str, Any], where: str) -> str:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, Mapping) else None
    name = driver.get("name") if isinstance(driver, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        raise SarifError(f"{where}.tool.driver.name must be a non-empty string")
    return name.strip()


def _rule_default_levels(run: Mapping[str, Any], where: str) -> dict[str, str]:
    """Return rule id -> default level for rules declared by the run's driver."""
    driver = run["tool"]["driver"]
    rules = driver.get("rules", [])
    if not isinstance(rules, list):
        raise SarifError(f"{where}.tool.driver.rules must be an array")
    defaults: dict[str, str] = {}
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        rule_id = rule.get("id")
        config = rule.get("defaultConfiguration")
        level = config.get("level") if isinstance(config, Mapping) else None
        if isinstance(rule_id, str) and level in LEVELS:
            defaults.setdefault(rule_id, level)
    return defaults


def _normalize_result(
    result: Any, tool: str, defaults: Mapping[str, str], where: str
) -> NormalizedFinding | None:
    if not isinstance(result, Mapping):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId must be a non-empty string")
    rule_id = rule_id.strip()
    message = result.get("message")
    text = message.get("text") if isinstance(message, Mapping) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text must be a non-empty string")
    text = text.strip()

    raw_level = result.get("level")
    if raw_level is None:
        level = defaults.get(rule_id, DEFAULT_LEVEL)
    elif isinstance(raw_level, str) and raw_level in (*LEVELS, _NONE_LEVEL):
        level = raw_level
    else:
        raise SarifError(f"{where}.level is not a valid SARIF level")
    if level == _NONE_LEVEL:
        return None

    path, line = _location(result.get("locations"), where)
    digest = hashlib.sha256(
        json.dumps(
            [rule_id, path, line, text], ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    return NormalizedFinding(
        tools=(tool,),
        rule_id=rule_id,
        level=level,
        message=text,
        path=path,
        line=line,
        fingerprint=digest,
    )


def _location(raw: Any, where: str) -> tuple[str, int]:
    """Return ``(path, start_line)`` from the first location; ``("", 0)`` if absent."""
    if raw is None:
        return "", 0
    if not isinstance(raw, list):
        raise SarifError(f"{where}.locations must be an array")
    if not raw:
        return "", 0
    first = raw[0]
    if not isinstance(first, Mapping):
        raise SarifError(f"{where}.locations[0] must be an object")
    physical = first.get("physicalLocation")
    if physical is None:
        return "", 0
    if not isinstance(physical, Mapping):
        raise SarifError(f"{where}.locations[0].physicalLocation must be an object")
    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    if uri is None:
        path = ""
    elif isinstance(uri, str):
        path = uri.strip()
    else:
        raise SarifError(f"{where}.locations[0] uri must be a string")
    region = physical.get("region")
    start = region.get("startLine") if isinstance(region, Mapping) else None
    if start is None:
        line = 0
    elif isinstance(start, int) and not isinstance(start, bool) and start >= 1:
        line = start
    else:
        raise SarifError(f"{where}.locations[0] startLine must be an integer >= 1")
    return path, line
