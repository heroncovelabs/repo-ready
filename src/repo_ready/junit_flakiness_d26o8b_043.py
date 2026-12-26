"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

XML is parsed with :mod:`xml.etree.ElementTree`; any DOCTYPE or ENTITY
declaration is rejected before parsing (fail-closed).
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

_FORBIDDEN_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_RANK = {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 2, STABLE_PASS: 3}


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit_xml(xml_text: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document (<testsuites> or <testsuite>) into cases."""
    if isinstance(xml_text, bytes):
        probe = xml_text.decode("utf-8", errors="ignore")
        # also catch UTF-16 style payloads
        probe += xml_text.decode("utf-16", errors="ignore") if b"\x00" in xml_text else ""
    else:
        probe = xml_text
    if _FORBIDDEN_RE.search(probe.replace("\x00", "")):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    cases: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without a name")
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
        cases.append(CaseResult(ident, status, duration))
    return cases


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[max(rank, 1) - 1], 6)


def _classify(executed: list[str]) -> str:
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    last_pass = max(i for i, s in enumerate(executed) if s == PASSED)
    if executed[-1] == FAILED and last_pass < len(executed) - 1 and all(
        s == FAILED for s in executed[last_pass + 1 :]
    ) and all(s == PASSED for s in executed[: last_pass + 1]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> dict:
    """Aggregate ordered runs (oldest first) into a deterministic report."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)
    tests = []
    skipped_only = []
    for ident in sorted(history):
        cases = history[ident]
        executed = [c for c in cases if c.status != SKIPPED]
        skipped = len(cases) - len(executed)
        if not executed:
            skipped_only.append(ident)
            continue
        passed = sum(1 for c in executed if c.status == PASSED)
        failed = len(executed) - passed
        tests.append(
            {
                "test": ident,
                "classification": _classify([c.status for c in executed]),
                "runs": len(executed),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "pass_rate": f"{passed}/{len(executed)}",
                "pass_rate_pct": round(100 * passed / len(executed), 4),
                "duration_p95": _p95([c.duration for c in executed]),
            }
        )
    tests.sort(
        key=lambda t: (
            _RANK[t["classification"]],
            abs(t["pass_rate_pct"] - 50.0) if t["classification"] == FLAKY else 0,
            -t["failed"],
            t["test"],
        )
    )
    counts = {k: 0 for k in _RANK}
    for t in tests:
        counts[t["classification"]] += 1
    return {
        "run_count": len(runs),
        "counts": counts,
        "skipped_only": skipped_only,
        "tests": tests,
    }


def analyze_xml_runs(documents: Sequence[str | bytes]) -> dict:
    return analyze_runs([parse_junit_xml(d) for d in documents])


def render_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def render_markdown(report: dict) -> str:
    lines = [
        "| Test | Classification | Pass rate | Failures | Skipped | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        name = t["test"].replace("|", "\\|")
        lines.append(
            f"| {name} | {t['classification']} | {t['pass_rate']} "
            f"({t['pass_rate_pct']}%) | {t['failed']} | {t['skipped']} "
            f"| {t['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
