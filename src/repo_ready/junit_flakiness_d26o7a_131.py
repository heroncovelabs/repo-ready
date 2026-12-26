"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  Documents containing DOCTYPE or
ENTITY declarations are rejected before parsing (fail-closed).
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

# Comments, CDATA sections and PIs are consumed first (left to right) so inert
# text inside them is not mistaken for a declaration.
_FORBIDDEN_RE = re.compile(
    r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<!\s*(?P<decl>DOCTYPE|ENTITY)",
    re.IGNORECASE | re.DOTALL,
)


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit(xml_text: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document into case results (report order)."""
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("XML is not valid UTF-8") from exc
    for found in _FORBIDDEN_RE.finditer(xml_text):
        if found.group("decl"):
            raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text.lstrip("\ufeff"))
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without name")
        cls = case.get("classname")
        ident = f"{cls}.{name}" if cls else name
        raw = case.get("time", "0") or "0"
        try:
            duration = float(raw)
        except ValueError as exc:
            raise JUnitFlakinessError(f"invalid time {raw!r} for {ident}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitFlakinessError(f"invalid time {raw!r} for {ident}")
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
    return ordered[max(rank, 1) - 1]


def _classify(executed: list[str]) -> str:
    if PASSED not in executed:
        return STABLE_FAIL if executed else STABLE_PASS
    if FAILED not in executed:
        return STABLE_PASS
    first_fail = executed.index(FAILED)
    if all(s == FAILED for s in executed[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: list[str | bytes]) -> dict:
    """Aggregate ordered runs (oldest first) into a deterministic report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        seen: dict[str, CaseResult] = {}
        for res in parse_junit(run):
            seen[res.identifier] = res  # last duplicate in a run wins
        for ident, res in seen.items():
            history.setdefault(ident, []).append(res)
    tests = []
    for ident in sorted(history):
        res = history[ident]
        executed = [r.status for r in res if r.status != SKIPPED]
        passes = executed.count(PASSED)
        fails = executed.count(FAILED)
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        flip_rate = flips / (len(executed) - 1) if len(executed) > 1 else 0.0
        tests.append(
            {
                "id": ident,
                "classification": _classify(executed),
                "runs": len(res),
                "executed": len(executed),
                "passed": passes,
                "failed": fails,
                "skipped": len(res) - len(executed),
                "pass_rate": round(passes / len(executed), 6) if executed else None,
                "flip_count": flips,
                "flakiness": round(flip_rate, 6),
                "duration_p95": round(_p95([r.duration for r in res if r.status != SKIPPED]), 6),
            }
        )
    tests.sort(key=lambda t: (-t["flakiness"], -t["failed"], t["id"]))
    counts = {k: 0 for k in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
    for t in tests:
        counts[t["classification"]] += 1
    return {"run_count": len(runs), "summary": counts, "tests": tests}


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def to_markdown(report: dict) -> str:
    lines = [
        "| Test | Class | Pass rate | Failures | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        rate = "n/a" if t["pass_rate"] is None else f"{t['pass_rate'] * 100:.2f}%"
        ident = t["id"].replace("|", "\\|")
        lines.append(
            f"| {ident} | {t['classification']} | {rate} | {t['failed']} "
            f"| {t['flakiness']:.3f} | {t['duration_p95']:.3f} |"
        )
    return "\n".join(lines) + "\n"
