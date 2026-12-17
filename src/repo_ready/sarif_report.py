"""Deterministic SARIF 2.1.0 renderer for GitHub code scanning.

``render_sarif`` turns a report dict (as produced by ``Report.to_dict`` or the
JSON renderer) into a SARIF log object that can be serialized with
``json.dumps`` and uploaded to GitHub Security.

Only finding ids, severities, messages and evidence paths are copied into the
log; every other report field (commands, contracts, ...) is ignored.  Evidence
paths that are absolute or escape the repository are dropped so host paths
never leak.  Malformed findings are skipped instead of raising, and rules and
results are sorted so equal reports always yield equal logs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from .models import FAIL, PASS, SKIP, WARN, repo_path

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "repo-ready"
SRCROOT = "%SRCROOT%"
UNKNOWN_RULE_ID = "repo-ready.unknown"

SEVERITY_LEVELS = {FAIL: "error", WARN: "warning", SKIP: "note", PASS: "none"}
DEFAULT_LEVEL = "warning"
# Most severe first: a rule's default level is the most severe of its results.
LEVEL_ORDER = ("error", "warning", "note", "none")


def render_sarif(report: Mapping[str, Any], *, tool_version: str = "0.3.0") -> dict[str, Any]:
    """Convert ``report`` into a SARIF 2.1.0 log dict.

    Each distinct finding id becomes exactly one rule (sorted by id) and each
    finding becomes one result referencing its rule by ``ruleId`` and
    ``ruleIndex``; identical findings collapse into one result.  Severities
    map ``FAIL``/``WARN``/``SKIP``/``PASS`` to the SARIF levels
    ``error``/``warning``/``note``/``none``; unknown severities map to
    ``warning``.  Raises ``TypeError`` if ``report`` is not a mapping
    and ``ValueError`` if ``tool_version`` is not a non-empty string.
    """
    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    if not isinstance(tool_version, str) or not tool_version.strip():
        raise ValueError("tool_version must be a non-empty string")

    findings = sorted(
        {_normalize_finding(item) for item in _iter_findings(report.get("findings"))},
        key=lambda f: (f[0], LEVEL_ORDER.index(f[1]), f[3], f[2]),
    )

    # Findings are sorted most severe first within each id, so the first
    # finding of an id fixes its rule's description and default level.
    rules: dict[str, dict[str, Any]] = {}
    for rule_id, level, message, _ in findings:
        if rule_id not in rules:
            rules[rule_id] = {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": message},
                "defaultConfiguration": {"level": level},
            }
    rule_ids = sorted(rules)
    rule_index = {rule_id: index for index, rule_id in enumerate(rule_ids)}

    results = [
        _result(rule_id, rule_index[rule_id], level, message, evidence)
        for rule_id, level, message, evidence in findings
    ]
    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": tool_version,
                        "rules": [rules[rule_id] for rule_id in rule_ids],
                    }
                },
                "results": results,
            }
        ],
    }


def _iter_findings(raw: Any) -> list[Mapping[str, Any]]:
    """Return the well-formed finding mappings from ``raw``, ignoring the rest."""
    if isinstance(raw, (str, bytes, Mapping)) or not hasattr(raw, "__iter__"):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _normalize_finding(item: Mapping[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    """Return ``(rule_id, level, message, evidence)`` for one finding dict."""
    rule_id = _text(item.get("id")) or UNKNOWN_RULE_ID
    level = SEVERITY_LEVELS.get(_text(item.get("severity")).upper(), DEFAULT_LEVEL)
    message = _text(item.get("message")) or rule_id
    return rule_id, level, message, _safe_paths(item.get("evidence"))


def _text(value: Any) -> str:
    """Return ``value`` as stripped text, or ``""`` for missing/non-scalar values."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return str(value).strip()


def _safe_paths(raw: Any) -> tuple[str, ...]:
    """Return sorted, unique repository-relative paths from ``raw``.

    Non-string entries, absolute paths and paths escaping the repository are
    dropped so host-specific locations never reach the SARIF log.
    """
    if isinstance(raw, str):
        raw = (raw,)
    elif isinstance(raw, (bytes, Mapping)) or not hasattr(raw, "__iter__"):
        return ()
    paths: set[str] = set()
    for path in raw:
        if not isinstance(path, str) or not path.strip():
            continue
        try:
            normalized = repo_path(path.strip())
        except ValueError:
            continue
        if normalized != ".":
            paths.add(normalized)
    return tuple(sorted(paths))


def _result(
    rule_id: str, index: int, level: str, message: str, evidence: tuple[str, ...]
) -> dict[str, Any]:
    """Build one SARIF result with a stable fingerprint for GitHub de-duplication."""
    digest = hashlib.sha256("\0".join((rule_id, message, *evidence)).encode("utf-8"))
    result: dict[str, Any] = {
        "ruleId": rule_id,
        "ruleIndex": index,
        "level": level,
        "message": {"text": message},
        "partialFingerprints": {"repoReadyFinding/v1": digest.hexdigest()},
    }
    if evidence:
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": path, "uriBaseId": SRCROOT}}}
            for path in evidence
        ]
    return result
