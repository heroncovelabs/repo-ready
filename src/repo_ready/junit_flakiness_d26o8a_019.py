"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  Skipped results are recorded but
excluded from pass rates and transitions.  XML containing DOCTYPE or ENTITY
declarations is rejected fail-closed before parsing.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_RE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse_junit_xml(xml: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document into case results in document order."""
    data = xml.encode("utf-8") if isinstance(xml, str) else bytes(xml)
    # Also catch UTF-16 style payloads by stripping NULs for the check.
    if _FORBIDDEN_RE.search(data) or _FORBIDDEN_RE.search(data.replace(b"\x00", b"")):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from None
    if _local(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    results: list[CaseResult] = []
    for case in root.iter():
        if _local(case.tag) != "testcase":
            continue
        name = case.get("name")
        if not name:
            raise JUnitParseError("testcase without name")
        cls = case.get("classname")
        ident = f"{cls}.{name}" if cls else name
        raw = case.get("time", "0") or "0"
        try:
            duration = float(raw)
        except ValueError:
            raise JUnitParseError(f"invalid time {raw!r} for {ident}") from None
        if not math.isfinite(duration) or duration < 0:
            raise JUnitParseError(f"invalid time {raw!r} for {ident}")
        tags = {_local(c.tag) for c in case}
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


def _classify(statuses: list[str]) -> str | None:
    real = [s for s in statuses if s != SKIPPED]
    if not real:
        return None
    if all(s == PASSED for s in real):
        return STABLE_PASS
    if all(s == FAILED for s in real):
        return STABLE_FAIL
    flips = sum(1 for a, b in zip(real, real[1:]) if a != b)
    if flips >= 2:
        return FLAKY
    # Exactly one transition: a persistent regression (pass -> fail) or a
    # persistent recovery (fail -> pass), which is now passing again.
    return NEWLY_REGRESSED if real[-1] == FAILED else STABLE_PASS


def analyze_runs(runs: list[str | bytes]) -> dict:
    """Aggregate ordered runs into a deterministic report dictionary."""
    per_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        seen: dict[str, CaseResult] = {}
        for res in parse_junit_xml(run):
            seen[res.identifier] = res  # last duplicate in a run wins
        for ident, res in seen.items():
            per_test.setdefault(ident, []).append(res)

    tests = []
    for ident, results in per_test.items():
        statuses = [r.status for r in results]
        real = [s for s in statuses if s != SKIPPED]
        category = _classify(statuses)
        passes = real.count(PASSED)
        fails = real.count(FAILED)
        transitions = sum(1 for a, b in zip(real, real[1:]) if a != b)
        rate = Fraction(passes, len(real)) if real else None
        tests.append(
            {
                "test": ident,
                "classification": category or "skipped_only",
                "runs": len(results),
                "passed": passes,
                "failed": fails,
                "skipped": statuses.count(SKIPPED),
                "transitions": transitions,
                "pass_rate": None if rate is None else f"{passes}/{len(real)}",
                "pass_rate_percent": None if rate is None else round(float(rate) * 100, 2),
                "duration_p95": _p95([r.duration for r in results if r.status != SKIPPED]),
            }
        )
    tests.sort(key=lambda t: (-t["transitions"], -t["failed"], t["test"]))
    counts: dict[str, int] = {}
    for t in tests:
        counts[t["classification"]] = counts.get(t["classification"], 0) + 1
    return {
        "run_count": len(runs),
        "summary": dict(sorted(counts.items())),
        "tests": tests,
    }


def render_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report['run_count']}",
        "",
        "| Test | Class | Pass rate | Transitions | Failures | Skipped | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        pct = "n/a" if t["pass_rate_percent"] is None else f"{t['pass_rate_percent']:.2f}%"
        lines.append(
            f"| {_cell(t['test'])} | {t['classification']} | {pct} | "
            f"{t['transitions']} | {t['failed']} | {t['skipped']} | "
            f"{t['duration_p95']:.3f} |"
        )
    return "\n".join(lines) + "\n"
