"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Documents containing DOCTYPE or ENTITY declarations are rejected (fail-closed)
before parsing. Runs are given in CI order (oldest first).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit_xml(data: str | bytes) -> list[CaseResult]:
    """Parse one JUnit report (testsuites or testsuite root)."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    probes = [raw.decode("latin-1")]
    for enc in ("utf-8", "utf-16", "utf-32"):
        try:
            probes.append(raw.decode(enc))
        except UnicodeError:
            pass
    if any(_FORBIDDEN_RE.search(p.replace("\x00", "")) for p in probes):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without name")
        cls = case.get("classname")
        ident = f"{cls}.{name}" if cls else name
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError:
            raise JUnitFlakinessError(f"invalid time for {ident}") from None
        if not math.isfinite(duration) or duration < 0:
            raise JUnitFlakinessError(f"invalid time for {ident}")
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        results.append(CaseResult(ident, status, duration))
    return results


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], 6)


def classify_runs(runs: list[str | bytes]) -> list[dict]:
    """Classify tests across ordered runs; returns ranked records."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for res in parse_junit_xml(run):
            history.setdefault(res.identifier, []).append(res)
    records = []
    for ident, items in history.items():
        executed = [i for i in items if i.status != SKIPPED]
        skipped = len(items) - len(executed)
        if not executed:
            continue
        passed = sum(1 for i in executed if i.status == PASSED)
        failed = len(executed) - passed
        seq = [i.status for i in executed]
        if failed == 0:
            label = STABLE_PASS
        elif passed == 0:
            label = STABLE_FAIL
        elif seq == [PASSED] * passed + [FAILED] * failed:
            label = NEWLY_REGRESSED
        else:
            label = FLAKY
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        records.append(
            {
                "test": ident,
                "classification": label,
                "runs": len(executed),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "pass_rate": f"{passed}/{len(executed)}",
                "pass_rate_value": round(passed / len(executed), 6),
                "transitions": flips,
                "duration_p95": _p95([i.duration for i in executed]),
            }
        )
    records.sort(
        key=lambda r: (-r["transitions"], -r["failed"], r["test"])
    )
    return records


def to_json(records: list[dict]) -> str:
    return json.dumps(records, sort_keys=True, indent=2, ensure_ascii=True)


def to_markdown(records: list[dict]) -> str:
    lines = [
        "| Test | Class | Pass rate | Failures | Transitions | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        name = r["test"].replace("|", "\\|")
        lines.append(
            f"| {name} | {r['classification']} | {r['pass_rate']} | "
            f"{r['failed']} | {r['transitions']} | {r['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
