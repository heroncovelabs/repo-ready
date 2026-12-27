"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given in CI order (oldest first).  Documents containing a DOCTYPE or
ENTITY declaration are rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from xml.parsers import expat
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_KNOWN_CHILDREN = frozenset(
    {"failure", "error", "skipped", "system-out", "system-err", "properties"}
)


def _reject_declarations(raw: bytes) -> None:
    """Reject real DOCTYPE/ENTITY declarations (CDATA/comments are fine)."""

    def _bad(*_args: object) -> None:
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _bad
    parser.EntityDeclHandler = _bad
    try:
        parser.Parse(raw, True)
    except expat.ExpatError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None


class JUnitFlakinessError(ValueError):
    """Raised for unsafe or malformed JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit_xml(xml: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document (``testsuites`` or ``testsuite`` root)."""
    if isinstance(xml, str):
        raw = xml.encode("utf-8")
    else:
        raw = bytes(xml)
    _reject_declarations(raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag}")
    results: list[CaseResult] = []
    seen: set[str] = set()
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without a name")
        classname = case.get("classname")
        ident = f"{classname}.{name}" if classname else name
        raw_time = case.get("time", "0") or "0"
        try:
            duration = float(raw_time)
        except ValueError:
            raise JUnitFlakinessError(f"invalid time for {ident}: {raw_time!r}") from None
        if duration != duration or duration < 0 or duration == float("inf"):
            raise JUnitFlakinessError(f"invalid time for {ident}: {raw_time!r}")
        if ident in seen:
            raise JUnitFlakinessError(f"duplicate testcase in one run: {ident}")
        seen.add(ident)
        tags = {child.tag for child in case}
        unknown = tags - _KNOWN_CHILDREN
        if unknown:
            raise JUnitFlakinessError(
                f"unsupported testcase child element(s) in {ident}: {sorted(unknown)}"
            )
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
    rank = (95 * len(ordered) + 99) // 100  # nearest rank, integer math
    return ordered[rank - 1]


def classify_runs(runs: list[list[CaseResult]]) -> list[dict]:
    """Classify tests across ordered runs; returns ranked records.

    Skipped or absent results are ignored for classification; tests never
    executed (pass/fail) are omitted.
    """
    history: dict[str, list[tuple[str, float]]] = {}
    skipped: dict[str, int] = {}
    for run in runs:
        last: dict[str, CaseResult] = {}
        for case in run:
            last[case.identifier] = case
        for ident, case in last.items():
            if case.status == SKIPPED:
                skipped[ident] = skipped.get(ident, 0) + 1
            else:
                history.setdefault(ident, []).append((case.status, case.duration))
    records = []
    for ident, obs in history.items():
        statuses = [s for s, _ in obs]
        passes = statuses.count(PASSED)
        fails = statuses.count(FAILED)
        total = len(statuses)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        if fails == 0:
            category = STABLE_PASS
        elif passes == 0:
            category = STABLE_FAIL
        elif flips == 1 and statuses[-1] == FAILED:
            category = NEWLY_REGRESSED
        else:
            category = FLAKY
        records.append(
            {
                "id": ident,
                "category": category,
                "passed": passes,
                "failed": fails,
                "skipped": skipped.get(ident, 0),
                "executions": total,
                "pass_rate": f"{passes}/{total}",
                "pass_rate_value": round(passes / total, 6),
                "transitions": flips,
                "duration_p95": round(_p95([d for _, d in obs]), 6),
            }
        )
    records.sort(key=lambda r: (-r["transitions"], -r["failed"], r["id"]))
    return records


def build_report(documents: list[str | bytes]) -> list[dict]:
    return classify_runs([parse_junit_xml(d) for d in documents])


def to_json(records: list[dict]) -> str:
    return json.dumps(records, sort_keys=True, indent=2)


def to_markdown(records: list[dict]) -> str:
    lines = [
        "| Test | Category | Pass rate | Failures | Transitions | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        ident = r["id"].replace("|", "\\|")
        lines.append(
            f"| {ident} | {r['category']} | {r['pass_rate']} | {r['failed']} "
            f"| {r['transitions']} | {r['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
