"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  Documents containing a DOCTYPE or
ENTITY declaration are rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# A DTD can only appear in the prolog (after an optional BOM, XML declaration,
# comments and processing instructions); text inside CDATA/comments is data.
_FORBIDDEN_RE = re.compile(
    r"\A\ufeff?\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!(?:DOCTYPE|ENTITY)",
    re.DOTALL | re.IGNORECASE,
)


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit_xml(xml: str | bytes) -> list[CaseResult]:
    """Parse one JUnit report (``testsuites`` or ``testsuite`` root)."""
    raw = xml.decode("utf-8", errors="replace") if isinstance(xml, bytes) else xml
    if _FORBIDDEN_RE.match(raw):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    # UTF-16 or other encodings could hide the markers from the text check.
    if isinstance(xml, bytes) and b"\x00" in xml:
        raise JUnitFlakinessError("unsupported encoding")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without name")
        classname = case.get("classname")
        ident = f"{classname}.{name}" if classname else name
        raw_time = case.get("time", "0") or "0"
        try:
            duration = float(raw_time)
        except ValueError:
            raise JUnitFlakinessError(f"invalid time: {raw_time!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise JUnitFlakinessError(f"invalid time: {raw_time!r}")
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
    return ordered[max(math.ceil(0.95 * len(ordered)) - 1, 0)]


def _classify(executed: list[str]) -> str:
    if not executed or all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    # passes followed by a single switch to failures that persist to the end
    first_fail = executed.index(FAILED)
    if all(s == PASSED for s in executed[:first_fail]) and all(
        s == FAILED for s in executed[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str | bytes]) -> dict:
    """Aggregate ordered runs (oldest first) into a deterministic report."""
    history: dict[str, list[tuple[str, float]]] = {}
    for run in runs:
        seen: dict[str, tuple[str, float]] = {}
        for case in parse_junit_xml(run):
            prev = seen.get(case.identifier)
            # A duplicate within one run: failure wins, durations add up.
            if prev is None:
                seen[case.identifier] = (case.status, case.duration)
            else:
                status = FAILED if FAILED in (prev[0], case.status) else (
                    PASSED if PASSED in (prev[0], case.status) else SKIPPED
                )
                seen[case.identifier] = (status, prev[1] + case.duration)
        for ident, item in seen.items():
            history.setdefault(ident, []).append(item)

    tests = []
    for ident, items in history.items():
        executed = [s for s, _ in items if s != SKIPPED]
        passes = executed.count(PASSED)
        fails = executed.count(FAILED)
        n = len(executed)
        classification = _classify(executed)
        flakiness = 0.0
        if n:
            flakiness = min(passes, fails) / n
        tests.append(
            {
                "test": ident,
                "classification": classification,
                "runs": len(items),
                "executed": n,
                "passed": passes,
                "failed": fails,
                "skipped": len(items) - n,
                "pass_rate": f"{passes}/{n}" if n else None,
                "pass_rate_value": round(passes / n, 6) if n else None,
                "flakiness": round(flakiness, 6),
                "duration_p95": round(_p95([d for s, d in items if s != SKIPPED]), 6),
            }
        )
    tests.sort(key=lambda t: (-t["flakiness"], -t["failed"], t["test"]))
    counts = {c: 0 for c in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
    for t in tests:
        counts[t["classification"]] += 1
    return {"run_count": len(runs), "summary": counts, "tests": tests}


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def to_markdown(report: dict) -> str:
    lines = [
        "| Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        name = t["test"].replace("|", "\\|")
        lines.append(
            f"| {name} | {t['classification']} | {t['pass_rate'] or 'n/a'} "
            f"| {t['failed']} | {t['flakiness']} | {t['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
