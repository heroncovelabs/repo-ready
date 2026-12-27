"""Multi-run JUnit XML parser and deterministic flaky-test classifier."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple, Union

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)

Case = Tuple[str, str, float]  # (test id, status, duration)


class JUnitError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


def parse_junit_xml(data: Union[str, bytes]) -> List[Case]:
    """Parse one JUnit document into (test_id, status, duration) tuples."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    # Also check a UTF-16 style payload by decoding NULs away.
    if _FORBIDDEN.search(raw) or _FORBIDDEN.search(raw.replace(b"\x00", b"")):
        raise JUnitError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitError(f"unexpected root element: {root.tag}")
    cases: List[Case] = []
    for tc in root.iter("testcase"):
        name = tc.get("name")
        if not name:
            raise JUnitError("testcase without name")
        classname = tc.get("classname") or ""
        tid = f"{classname}.{name}" if classname else name
        try:
            duration = float(tc.get("time") or 0.0)
        except ValueError as exc:
            raise JUnitError(f"invalid time for {tid}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitError(f"invalid time for {tid}")
        if tc.find("failure") is not None or tc.find("error") is not None:
            status = FAIL
        elif tc.find("skipped") is not None:
            status = SKIP
        else:
            status = PASS
        cases.append((tid, status, duration))
    return cases


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def classify_runs(runs: Sequence[Union[str, bytes]]) -> Dict[str, object]:
    """Classify tests across ordered runs (oldest first)."""
    history: Dict[str, List[Tuple[str, float]]] = {}
    for run in runs:
        seen = set()
        for tid, status, dur in parse_junit_xml(run):
            if tid in seen:
                raise JUnitError(f"duplicate test id in one run: {tid}")
            seen.add(tid)
            history.setdefault(tid, []).append((status, dur))
    tests = []
    skipped_only = []
    for tid in sorted(history):
        entries = history[tid]
        executed = [(s, d) for s, d in entries if s != SKIP]
        if not executed:
            skipped_only.append(tid)
            continue
        statuses = [s for s, _ in executed]
        passes = statuses.count(PASS)
        fails = statuses.count(FAIL)
        total = len(statuses)
        if fails == 0:
            category = "stable_pass"
        elif passes == 0:
            category = "stable_fail"
        elif statuses == [PASS] * passes + [FAIL] * fails:
            category = "newly_regressed"
        else:
            category = "flaky"
        rate = Fraction(passes, total)
        flakiness = 2 * min(rate, 1 - rate)
        tests.append(
            {
                "test": tid,
                "category": category,
                "runs": total,
                "passes": passes,
                "failures": fails,
                "skipped": len(entries) - total,
                "pass_rate": f"{rate.numerator}/{rate.denominator}",
                "pass_rate_pct": round(float(rate) * 100, 4),
                "flakiness": round(float(flakiness), 6),
                "duration_p95": round(_p95([d for _, d in executed]), 6),
                "_flak": flakiness,
            }
        )
    tests.sort(key=lambda t: (-t["_flak"], -t["failures"], t["test"]))
    for t in tests:
        del t["_flak"]
    return {
        "run_count": len(runs),
        "tests": tests,
        "skipped_only": skipped_only,
    }


def to_json(result: Dict[str, object]) -> str:
    return json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True)


def to_markdown(result: Dict[str, object]) -> str:
    lines = [
        "| Test | Category | Pass rate | Failures | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in result["tests"]:  # type: ignore[union-attr]
        name = str(t["test"]).replace("|", "\\|")
        lines.append(
            f"| {name} | {t['category']} | {t['pass_rate']} | "
            f"{t['failures']} | {t['flakiness']} | {t['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
