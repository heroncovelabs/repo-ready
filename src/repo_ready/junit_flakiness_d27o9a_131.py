"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  Skipped results are ignored for
classification.  Documents containing DOCTYPE or ENTITY declarations are
rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from xml.parsers import expat
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit(xml_text: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document into case results in document order."""
    if not isinstance(xml_text, (str, bytes)):
        raise JUnitFlakinessError("XML input must be str or bytes")

    def _reject(*_args: object) -> None:
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")

    # Real declarations only: text inside CDATA or comments never triggers these.
    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = _reject
    guard.EntityDeclHandler = _reject
    try:
        guard.Parse(xml_text, True)
        root = ET.fromstring(xml_text)
    except (ET.ParseError, expat.ExpatError) as exc:
        raise JUnitFlakinessError(f"malformed XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    cases: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without name")
        classname = case.get("classname")
        ident = f"{classname}.{name}" if classname else name
        raw = case.get("time", "0") or "0"
        try:
            duration = float(raw)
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
        cases.append(CaseResult(ident, status, duration))
    return cases


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(executed: list[str]) -> str:
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if all(s == FAILED for s in executed[first_fail:]) and first_fail > 0:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str | bytes]) -> dict:
    """Aggregate ordered runs (oldest first) into a deterministic report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        seen: dict[str, CaseResult] = {}
        for result in parse_junit(run):
            seen[result.identifier] = result  # last duplicate in a run wins
        for ident, result in seen.items():
            history.setdefault(ident, []).append(result)
    tests = []
    skipped_only = []
    for ident in sorted(history):
        results = history[ident]
        executed = [r.status for r in results if r.status != SKIPPED]
        if not executed:
            skipped_only.append(ident)
            continue
        passes = executed.count(PASSED)
        fails = executed.count(FAILED)
        rate = Fraction(passes, len(executed))
        flakiness = Fraction(min(passes, fails), len(executed))
        durations = [r.duration for r in results if r.status != SKIPPED]
        tests.append(
            {
                "test": ident,
                "classification": _classify(executed),
                "runs": len(executed),
                "passed": passes,
                "failed": fails,
                "skipped": len(results) - len(executed),
                "pass_rate": f"{passes}/{len(executed)}",
                "pass_rate_pct": round(float(rate) * 100, 4),
                "flakiness": round(float(flakiness), 4),
                "duration_p95": round(_p95(durations), 6),
                "_flak": flakiness,
            }
        )
    tests.sort(key=lambda t: (-t["_flak"], -t["failed"], t["test"]))
    for t in tests:
        del t["_flak"]
    counts = {k: 0 for k in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
    for t in tests:
        counts[t["classification"]] += 1
    return {
        "run_count": len(runs),
        "summary": counts,
        "tests": tests,
        "skipped_only": sorted(skipped_only),
    }


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: dict) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report['run_count']}",
        "",
        "| Test | Class | Pass rate | Failures | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        lines.append(
            f"| {_cell(t['test'])} | {t['classification']} | "
            f"{t['pass_rate']} ({t['pass_rate_pct']}%) | {t['failed']} | "
            f"{t['flakiness']} | {t['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
