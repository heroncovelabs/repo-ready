"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``testsuites`` or ``testsuite`` root).
Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing (fail-closed).  Runs are given in chronological order.

Classes: ``stable_pass``, ``stable_fail``, ``flaky`` (mixed results) and
``newly_regressed`` (passed earlier, failing in the latest executed run with
no earlier failure).  Skipped results are not executed and are ignored for
classification; tests that never executed are omitted.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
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

_FORBIDDEN_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def parse_junit_xml(source: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in report order."""
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError:
            # UTF-16 etc.: check raw bytes for forbidden payloads too.
            probe = source.replace(b"\x00", b"").decode("latin-1")
            if _FORBIDDEN_RE.search(probe):
                raise JUnitFlakinessError("DOCTYPE/ENTITY is not allowed") from None
            raise JUnitFlakinessError("report is not valid UTF-8") from None
    else:
        text = source.lstrip("\ufeff")
    if _FORBIDDEN_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY is not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid XML: {exc}") from None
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
            raise JUnitFlakinessError(f"invalid time: {raw!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise JUnitFlakinessError(f"invalid time: {raw!r}")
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


def _rate_text(passed: int, total: int) -> str:
    scaled = (passed * 10000 * 2 + total) // (2 * total)  # round half up
    return f"{scaled // 100}.{scaled % 100:02d}"


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> list[dict]:
    """Classify tests across ordered runs; result is ranked deterministically."""
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.identifier, []).append(case)
    rows = []
    for ident, results in history.items():
        executed = [r for r in results if r.status != SKIPPED]
        if not executed:
            continue
        seq = [r.status for r in executed]
        passed = seq.count(PASSED)
        failed = seq.count(FAILED)
        if failed == 0:
            cls = STABLE_PASS
        elif passed == 0:
            cls = STABLE_FAIL
        elif seq[-1] == FAILED and failed == 1:
            cls = NEWLY_REGRESSED
        else:
            cls = FLAKY
        transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        score = Fraction(transitions, len(seq) - 1) if len(seq) > 1 else Fraction(0)
        rows.append(
            {
                "test": ident,
                "classification": cls,
                "executed": len(seq),
                "passed": passed,
                "failed": failed,
                "skipped": len(results) - len(executed),
                "pass_rate": _rate_text(passed, len(seq)),
                "flakiness": f"{float(score):.4f}",
                "duration_p95": round(_p95([r.duration for r in executed]), 6),
                "_score": score,
            }
        )
    rows.sort(key=lambda r: (-r["_score"], -r["failed"], r["test"]))
    for r in rows:
        del r["_score"]
    return rows


def analyze(documents: Sequence[str | bytes]) -> list[dict]:
    """Parse ordered XML documents and classify."""
    return classify_runs([parse_junit_xml(d) for d in documents])


def to_json(rows: list[dict]) -> str:
    return json.dumps(rows, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Test | Class | Pass rate % | Failures | Runs | Skipped | p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {_cell(r['test'])} | {r['classification']} | {r['pass_rate']} "
            f"| {r['failed']} | {r['executed']} | {r['skipped']} "
            f"| {r['duration_p95']} |"
        )
    return "\n".join(lines) + "\n"
