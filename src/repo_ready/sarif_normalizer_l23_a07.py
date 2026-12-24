"""Parse SARIF 2.1.0 logs into normalized findings with stable fingerprints.

Pure standard library.  :func:`parse_sarif` accepts a JSON string, bytes or an
already-decoded mapping and returns a :class:`SarifLog` after validating the
structure.  :func:`normalize_findings` converts every result of every run into
a :class:`Finding` whose ``fingerprint`` is a SHA-256 digest of the rule id, primary location
and message (not the tool name), so equal content from any tool yields the
same fingerprint.

Malformed input fails closed: any structural problem raises
:class:`SarifError` with a message naming the offending JSON path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SARIF_VERSION",
    "LEVELS",
    "Finding",
    "SarifError",
    "SarifLog",
    "normalize_findings",
    "parse_sarif",
]

SARIF_VERSION = "2.1.0"
LEVELS: tuple[str, ...] = ("error", "warning", "note", "none")
_DEFAULT_LEVEL = "warning"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or lacks required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized static-analysis result.

    ``path`` is the primary artifact URI (empty when the result has no
    location) and ``line`` the 1-based start line (0 when unknown).
    """

    tool: str
    rule_id: str
    level: str
    message: str
    path: str
    line: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "path": self.path,
            "line": self.line,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class SarifLog:
    """A validated SARIF log: the decoded document and its run count."""

    document: Mapping[str, Any]

    @property
    def runs(self) -> list[Mapping[str, Any]]:
        return list(self.document["runs"])


def _fail(where: str, problem: str) -> SarifError:
    return SarifError(f"{where}: {problem}")


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(where, "must be an object")
    return value


def _require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(where, "must be an array")
    return value


def _require_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, "must be a non-empty string")
    return value.strip()


def parse_sarif(source: str | bytes | Mapping[str, Any]) -> SarifLog:
    """Validate a SARIF 2.1.0 log and return it as a :class:`SarifLog`.

    Raises :class:`SarifError` for invalid JSON, a non-object document, a
    missing or unsupported ``version``, a missing or empty ``runs`` array, or
    any run without ``tool.driver.name``.  Raises ``TypeError`` for other
    source types.
    """
    if isinstance(source, (str, bytes)):
        try:
            document = json.loads(source)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SarifError(f"invalid JSON: {exc}") from exc
    elif isinstance(source, Mapping):
        document = source
    else:
        raise TypeError("source must be str, bytes or a mapping")

    document = _require_mapping(document, "$")
    version = document.get("version")
    if version != SARIF_VERSION:
        raise _fail("$.version", f"must be {SARIF_VERSION!r}, got {version!r}")
    runs = _require_list(document.get("runs"), "$.runs")
    if not runs:
        raise _fail("$.runs", "must contain at least one run")
    for index, run in enumerate(runs):
        where = f"$.runs[{index}]"
        run = _require_mapping(run, where)
        tool = _require_mapping(run.get("tool"), f"{where}.tool")
        driver = _require_mapping(tool.get("driver"), f"{where}.tool.driver")
        _require_text(driver.get("name"), f"{where}.tool.driver.name")
        if "results" in run:
            _require_list(run["results"], f"{where}.results")
    return SarifLog(document=document)


def _fingerprint(rule_id: str, path: str, line: int, message: str) -> str:
    """Return a stable SHA-256 hex digest of the finding's identifying content.

    The tool name is deliberately excluded so that the same finding reported
    by two tools shares a fingerprint and is de-duplicated.
    """
    payload = "\0".join((rule_id, path, str(line), message))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _primary_location(result: Mapping[str, Any]) -> tuple[str, int]:
    """Return ``(uri, start_line)`` of the first physical location, or ``("", 0)``."""
    locations = result.get("locations")
    if not isinstance(locations, list) or not locations:
        return "", 0
    physical = locations[0].get("physicalLocation") if isinstance(locations[0], Mapping) else None
    if not isinstance(physical, Mapping):
        return "", 0
    artifact = physical.get("artifactLocation")
    uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
    uri = uri.strip() if isinstance(uri, str) else ""
    region = physical.get("region")
    line = region.get("startLine") if isinstance(region, Mapping) else None
    if isinstance(line, bool) or not isinstance(line, int) or line < 0:
        line = 0
    return uri, line


def normalize_findings(log: SarifLog) -> tuple[Finding, ...]:
    """Convert every result of every run in ``log`` into a :class:`Finding`.

    A result's rule id comes from ``ruleId`` (falling back to the rule's
    ``id`` via ``ruleIndex``); its level from ``level`` (falling back to the
    rule's ``defaultConfiguration.level``, then ``warning``).  Results without
    a usable rule id or message raise :class:`SarifError`.  Raises
    ``TypeError`` if ``log`` is not a :class:`SarifLog`.
    """
    if not isinstance(log, SarifLog):
        raise TypeError("log must be a SarifLog")
    findings: list[Finding] = []
    for run_index, run in enumerate(log.runs):
        where = f"$.runs[{run_index}]"
        driver = run["tool"]["driver"]
        tool = driver["name"].strip()
        rules = driver.get("rules") or []
        results = _require_list(run.get("results", []), f"{where}.results")
        for result_index, result in enumerate(results):
            rwhere = f"{where}.results[{result_index}]"
            result = _require_mapping(result, rwhere)
            rule_id = result.get("ruleId")
            rule = None
            index = result.get("ruleIndex")
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(rules):
                rule = rules[index] if isinstance(rules[index], Mapping) else None
            if rule_id is None and rule is not None:
                rule_id = rule.get("id")
            rule_id = _require_text(rule_id, f"{rwhere}.ruleId")
            message_obj = _require_mapping(result.get("message"), f"{rwhere}.message")
            message = _require_text(message_obj.get("text"), f"{rwhere}.message.text")
            level = result.get("level")
            if level is None and rule is not None:
                default = rule.get("defaultConfiguration")
                level = default.get("level") if isinstance(default, Mapping) else None
            level = level if level in LEVELS else _DEFAULT_LEVEL
            path, line = _primary_location(result)
            findings.append(
                Finding(
                    tool=tool,
                    rule_id=rule_id,
                    level=level,
                    message=message,
                    path=path,
                    line=line,
                    fingerprint=_fingerprint(rule_id, path, line, message),
                )
            )
    return tuple(findings)
