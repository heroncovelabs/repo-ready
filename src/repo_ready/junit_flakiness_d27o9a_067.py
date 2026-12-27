"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  XML carrying a DOCTYPE or ENTITY
declaration is rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from xml.parsers import expat
from collections.abc import Sequence
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"


class JUnitError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


def parse_junit_xml(text: str | bytes) -> list[dict]:
    """Return ``[{"id", "status", "duration"}]`` in report order."""
    def _reject(*_args: object) -> None:
        raise JUnitError("DOCTYPE/ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _reject
    scanner.EntityDeclHandler = _reject
    scanner.UnparsedEntityDeclHandler = _reject
    try:
        scanner.Parse(text, True)
        root = ET.fromstring(text)
    except (ET.ParseError, expat.ExpatError) as exc:
        raise JUnitError(f"invalid XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitError(f"unexpected root element: {root.tag}")
    cases: list[dict] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitError("testcase without name")
        cls = case.get("classname")
        ident = f"{cls}.{name}" if cls else name
        raw_time = case.get("time", "0") or "0"
        try:
            duration = float(raw_time)
        except ValueError:
            raise JUnitError(f"invalid time: {raw_time!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise JUnitError(f"invalid time: {raw_time!r}")
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        cases.append({"id": ident, "status": status, "duration": duration})
    return cases


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[max(rank, 1) - 1], 6)


def classify_runs(runs: Sequence[str | bytes]) -> list[dict]:
    """Classify every test across ordered runs; result is sorted by rank."""
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        seen: dict[str, dict] = {}
        for case in parse_junit_xml(run):
            prev = seen.get(case["id"])
            # A duplicate id in one run: failure wins over pass over skip.
            if prev is None or _rank(case["status"]) > _rank(prev["status"]):
                seen[case["id"]] = case
        for ident, case in seen.items():
            history.setdefault(ident, []).append(case["status"])
            if case["status"] != SKIPPED:
                durations.setdefault(ident, []).append(case["duration"])
    results = []
    for ident, statuses in history.items():
        executed = [s for s in statuses if s != SKIPPED]
        passes = executed.count(PASSED)
        fails = executed.count(FAILED)
        total = len(executed)
        if total == 0 or fails == 0:
            cls = STABLE_PASS
        elif passes == 0:
            cls = STABLE_FAIL
        elif executed[-1] == FAILED and all(s == PASSED for s in executed[:-1]):
            cls = NEWLY_REGRESSED
        else:
            cls = FLAKY
        rate = Fraction(passes, total) if total else None
        score = Fraction(0)
        if cls == FLAKY and rate is not None:
            score = 1 - abs(2 * rate - 1)
        results.append(
            {
                "id": ident,
                "classification": cls,
                "runs": len(statuses),
                "executed": total,
                "passed": passes,
                "failed": fails,
                "skipped": len(statuses) - total,
                "pass_rate": None if rate is None else f"{rate.numerator}/{rate.denominator}",
                "pass_rate_pct": None if rate is None else round(float(rate) * 100, 4),
                "duration_p95": _p95(durations.get(ident, [])),
                "_score": score,
            }
        )
    results.sort(key=lambda r: (-r["_score"], -r["failed"], r["id"]))
    for r in results:
        r["flakiness"] = round(float(r.pop("_score")), 6)
    return results


def _rank(status: str) -> int:
    return {SKIPPED: 0, PASSED: 1, FAILED: 2}[status]


def to_json(results: list[dict]) -> str:
    return json.dumps(results, sort_keys=True, indent=2)


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def to_markdown(results: list[dict]) -> str:
    lines = [
        "| Test | Class | Pass rate | Failures | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        rate = "n/a" if r["pass_rate"] is None else f"{r['pass_rate']} ({r['pass_rate_pct']}%)"
        lines.append(
            f"| {_cell(r['id'])} | {r['classification']} | {rate} | "
            f"{r['failed']} | {r['flakiness']} | {r['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
