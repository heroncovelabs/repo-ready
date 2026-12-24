"""Parse SARIF 2.1.0 logs into normalized, fingerprinted findings.

Pure standard library.  :func:`parse_sarif` takes a SARIF log as a JSON
string, bytes or an already-decoded mapping and returns a tuple of
:class:`Finding` objects, one per result, in document order.

Each finding carries a stable ``fingerprint``: a SHA-256 hex digest over the
tool name, rule id, level, message text and the sorted artifact URIs of the
result.  The fingerprint does not depend on line numbers, so it survives
unrelated edits and is identical for identical content.

Malformed input fails closed: a non-JSON document, a wrong ``version``, a
missing or empty ``runs`` list, a run without ``tool.driver.name``, or a
result without a ``ruleId`` or ``message.text`` raises :class:`SarifError`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LEVELS",
    "Finding",
    "SarifError",
    "fingerprint_for",
    "parse_sarif",
]

#: SARIF result levels accepted by this module.
LEVELS: tuple[str, ...] = ("error", "warning", "note", "none")
#: Level used when a result omits ``level`` (SARIF default is ``warning``).
DEFAULT_LEVEL = "warning"
SUPPORTED_VERSION = "2.1.0"


class SarifError(ValueError):
    """Raised when a SARIF document is malformed or misses required fields."""


@dataclass(frozen=True)
class Finding:
    """One normalized SARIF result.

    ``uris`` is a sorted tuple of unique artifact URIs; ``line`` is the
    start line of the first physical location, or ``0`` when unknown.
    """

    tool: str
    rule_id: str
    level: str
    message: str
    uris: tuple[str, ...]
    line: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "rule_id": self.rule_id,
            "level": self.level,
            "message": self.message,
            "uris": list(self.uris),
            "line": self.line,
            "fingerprint": self.fingerprint,
        }


def fingerprint_for(
    tool: str, rule_id: str, level: str, message: str, uris: tuple[str, ...]
) -> str:
    """Return the stable SHA-256 hex fingerprint of a finding's content.

    Fields are joined with NUL separators; ``uris`` are sorted so their order
    in the input does not change the digest.
    """
    parts = [tool, rule_id, level, message, *sorted(set(uris))]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def parse_sarif(source: Any) -> tuple[Finding, ...]:
    """Parse a SARIF 2.1.0 log and return its results as :class:`Finding` objects.

    ``source`` may be ``str`` or ``bytes`` holding JSON, or a mapping already
    decoded from JSON.  Raises :class:`SarifError` for any structural problem.
    """
    log = _load(source)
    if log.get("version") != SUPPORTED_VERSION:
        raise SarifError(f"unsupported SARIF version: {log.get('version')!r}")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SarifError("SARIF log must contain a non-empty 'runs' list")
    findings: list[Finding] = []
    for run_index, run in enumerate(runs):
        findings.extend(_parse_run(run, run_index))
    return tuple(findings)


def _load(source: Any) -> dict[str, Any]:
    """Decode ``source`` into a top-level SARIF mapping or raise ``SarifError``."""
    if isinstance(source, (bytes, bytearray)):
        try:
            source = bytes(source).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SarifError(f"SARIF bytes are not UTF-8: {exc}") from exc
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise SarifError(f"SARIF is not valid JSON: {exc}") from exc
    if not isinstance(source, dict):
        raise SarifError("SARIF root must be a JSON object")
    return source


def _parse_run(run: Any, run_index: int) -> list[Finding]:
    """Return the findings of one run; every problem raises ``SarifError``."""
    where = f"runs[{run_index}]"
    if not isinstance(run, dict):
        raise SarifError(f"{where} must be an object")
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, dict) else None
    if not isinstance(driver, dict):
        raise SarifError(f"{where}.tool.driver must be an object")
    tool_name = driver.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise SarifError(f"{where}.tool.driver.name must be a non-empty string")
    tool_name = tool_name.strip()
    results = run.get("results", [])
    if not isinstance(results, list):
        raise SarifError(f"{where}.results must be a list")
    return [
        _parse_result(result, tool_name, f"{where}.results[{index}]")
        for index, result in enumerate(results)
    ]


def _parse_result(result: Any, tool_name: str, where: str) -> Finding:
    """Normalize one SARIF result object into a :class:`Finding`."""
    if not isinstance(result, dict):
        raise SarifError(f"{where} must be an object")
    rule_id = result.get("ruleId")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise SarifError(f"{where}.ruleId must be a non-empty string")
    message = result.get("message")
    text = message.get("text") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise SarifError(f"{where}.message.text must be a non-empty string")
    level = result.get("level", DEFAULT_LEVEL)
    if level not in LEVELS:
        raise SarifError(f"{where}.level must be one of {', '.join(LEVELS)}")
    uris, line = _locations(result.get("locations", []), where)
    rule_id = rule_id.strip()
    text = text.strip()
    return Finding(
        tool=tool_name,
        rule_id=rule_id,
        level=level,
        message=text,
        uris=uris,
        line=line,
        fingerprint=fingerprint_for(tool_name, rule_id, level, text, uris),
    )


def _locations(raw: Any, where: str) -> tuple[tuple[str, ...], int]:
    """Return ``(sorted unique uris, first start line)`` from a locations list."""
    if not isinstance(raw, list):
        raise SarifError(f"{where}.locations must be a list")
    uris: set[str] = set()
    line = 0
    for index, location in enumerate(raw):
        physical = location.get("physicalLocation") if isinstance(location, dict) else None
        if not isinstance(physical, dict):
            raise SarifError(f"{where}.locations[{index}].physicalLocation must be an object")
        artifact = physical.get("artifactLocation")
        uri = artifact.get("uri") if isinstance(artifact, dict) else None
        if isinstance(uri, str) and uri.strip():
            uris.add(uri.strip())
        region = physical.get("region")
        start = region.get("startLine") if isinstance(region, dict) else None
        if not line and isinstance(start, int) and not isinstance(start, bool) and start > 0:
            line = start
    return tuple(sorted(uris)), line
