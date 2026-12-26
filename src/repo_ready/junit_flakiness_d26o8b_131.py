"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Reports are parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a DOCTYPE or ENTITY declaration is rejected before parsing
(fail-closed).  Runs are given in CI order (oldest first).

Classification uses executed (non-skipped) results only:

* ``stable_pass``: every executed result passed (or nothing executed).
* ``stable_fail``: every executed result failed.
* ``newly_regressed``: the latest executed result failed, all earlier passed.
* ``flaky``: any other mix of passes and failures.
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

_FORBIDDEN_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


@dataclass(frozen=True)
class CaseResult:
    identifier: str
    status: str
    duration: float


def _to_bytes(xml: str | bytes) -> bytes:
    if isinstance(xml, str):
        return xml.encode("utf-8")
    if isinstance(xml, (bytes, bytearray)):
        return bytes(xml)
    raise JUnitFlakinessError("XML input must be str or bytes")


def _reject_forbidden(data: bytes) -> None:
    candidates = [data]
    for enc in ("utf-16", "utf-32"):
        try:
            candidates.append(data.decode(enc).encode("utf-8"))
        except (UnicodeError, ValueError):
            pass
    for cand in candidates:
        if _FORBIDDEN_RE.search(cand):
            raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    if b"\x00" in data and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise JUnitFlakinessError("unsupported encoding")


def parse_junit_xml(xml: str | bytes) -> list[CaseResult]:
    """Parse one JUnit document (``testsuites`` or ``testsuite`` root)."""
    data = _to_bytes(xml)
    _reject_forbidden(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected root element: {root.tag!r}")
    cases: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise JUnitFlakinessError("testcase without a name")
        classname = case.get("classname")
        identifier = f"{classname}.{name}" if classname else name
        raw = case.get("time", "0") or "0"
        try:
            duration = float(raw)
        except ValueError as exc:
            raise JUnitFlakinessError(f"invalid time {raw!r} for {identifier}") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitFlakinessError(f"invalid time {raw!r} for {identifier}")
        tags = {child.tag for child in case}
        if tags & _FAILURE_TAGS:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        cases.append(CaseResult(identifier, status, duration))
    return cases


def _merge_run(cases: list[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse duplicate ids inside one run: failed > passed > skipped."""
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    merged: dict[str, tuple[str, float]] = {}
    for c in cases:
        if c.identifier in merged:
            status, dur = merged[c.identifier]
            if rank[c.status] > rank[status]:
                status = c.status
            merged[c.identifier] = (status, dur + c.duration)
        else:
            merged[c.identifier] = (c.status, c.duration)
    return merged


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[max(rank, 1) - 1]


def classify_runs(runs: list[list[CaseResult]]) -> list[dict]:
    """Classify tests across ordered runs; returns ranked result rows."""
    per_test: dict[str, list[tuple[str, float]]] = {}
    for run in runs:
        for ident, item in _merge_run(run).items():
            per_test.setdefault(ident, []).append(item)
    rows: list[dict] = []
    for ident, results in per_test.items():
        executed = [(s, d) for s, d in results if s != SKIPPED]
        skipped = len(results) - len(executed)
        passes = sum(1 for s, _ in executed if s == PASSED)
        fails = len(executed) - passes
        statuses = [s for s, _ in executed]
        if fails == 0:
            label = STABLE_PASS
        elif passes == 0:
            label = STABLE_FAIL
        elif statuses[-1] == FAILED and all(s == PASSED for s in statuses[:-1]):
            label = NEWLY_REGRESSED
        else:
            label = FLAKY
        n = len(executed)
        rate = passes / n if n else None
        flakiness = 0.0 if not n else 1 - abs(passes - fails) / n
        rows.append(
            {
                "test": ident,
                "classification": label,
                "runs": len(results),
                "executed": n,
                "passed": passes,
                "failed": fails,
                "skipped": skipped,
                "pass_rate": None if rate is None else round(rate, 6),
                "flakiness": round(flakiness, 6),
                "duration_p95": round(_p95([d for _, d in executed]), 6),
            }
        )
    rows.sort(key=lambda r: (-r["flakiness"], -r["failed"], r["test"]))
    return rows


def analyze(xml_runs: list[str | bytes]) -> list[dict]:
    """Parse ordered report documents and classify the tests."""
    return classify_runs([parse_junit_xml(x) for x in xml_runs])


def to_json(rows: list[dict]) -> str:
    return json.dumps(rows, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Test | Classification | Pass rate | Passed | Failed | Skipped | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        rate = "n/a" if r["pass_rate"] is None else f"{r['pass_rate'] * 100:.2f}%"
        lines.append(
            f"| {_cell(r['test'])} | {r['classification']} | {rate} | {r['passed']} "
            f"| {r['failed']} | {r['skipped']} | {r['flakiness']:.4f} "
            f"| {r['duration_p95']:.3f} |"
        )
    return "\n".join(lines) + "\n"
