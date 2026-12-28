"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Each run is one JUnit XML document; runs are given in CI order (oldest
first).  Documents containing a DOCTYPE or ENTITY declaration are rejected
before parsing (fail-closed).  Skipped results are counted but never take part
in the pass rate or classification; a test that was only ever skipped is
reported as ``stable_pass`` with a ``null`` pass rate.

Classes: ``stable_pass``, ``stable_fail``, ``newly_regressed`` (executed
results are passes followed by failures, a single pass-to-fail transition) and
``flaky`` (any other mix).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitFlakinessError(ValueError):
    """Raised for malformed or unsafe JUnit input."""


def _to_text(xml: str | bytes) -> str:
    if isinstance(xml, bytes):
        if b"\x00" in xml:
            raise JUnitFlakinessError("unsupported XML encoding")
        try:
            return xml.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return xml.decode("latin-1")
            except UnicodeDecodeError as exc:  # pragma: no cover
                raise JUnitFlakinessError("undecodable XML") from exc
    if isinstance(xml, str):
        return xml
    raise TypeError("xml must be str or bytes")


def parse_junit(xml: str | bytes) -> dict[str, tuple[str, float | None]]:
    """Parse one JUnit document into ``{test_id: (status, duration)}``.

    Duplicate ids inside one document collapse: failed beats passed beats
    skipped; the longest duration is kept.
    """
    text = _to_text(xml)
    if _FORBIDDEN_RE.search(text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    if text.lstrip().startswith("<?xml"):
        # ElementTree rejects str input carrying an encoding declaration.
        data: str | bytes = text.encode("utf-8")
    else:
        data = text
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitFlakinessError("malformed XML") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError("root element must be testsuites or testsuite")

    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    result: dict[str, tuple[str, float | None]] = {}
    for case in root.iter("testcase"):
        name = (case.get("name") or "").strip()
        if not name:
            raise JUnitFlakinessError("testcase without a name")
        classname = (case.get("classname") or "").strip()
        ident = f"{classname}.{name}" if classname else name
        tags = {child.tag for child in case}
        if tags & _FAILURE_TAGS:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        duration: float | None = None
        raw = case.get("time")
        if raw is not None and raw.strip() != "":
            try:
                duration = float(raw)
            except ValueError as exc:
                raise JUnitFlakinessError("invalid testcase time") from exc
            if not math.isfinite(duration) or duration < 0:
                raise JUnitFlakinessError("invalid testcase time")
        prev = result.get(ident)
        if prev is not None:
            pstatus, pdur = prev
            if rank[pstatus] > rank[status]:
                status = pstatus
            if pdur is not None and (duration is None or pdur > duration):
                duration = pdur
        result[ident] = (status, duration)
    return result


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (95 * len(ordered) + 99) // 100 - 1  # nearest rank
    return round(ordered[index], 6)


def _rate(passed: int, executed: int) -> str | None:
    """Exact pass rate in [0, 1] as a 4-decimal string (half up, integer math)."""
    if executed == 0:
        return None
    scaled = (passed * 20000 + executed) // (2 * executed)
    return f"{scaled // 10000}.{scaled % 10000:04d}"


def _classify(executed: list[str]) -> str:
    if not executed or all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if all(s == PASSED for s in executed[:first_fail]) and all(
        s == FAILED for s in executed[first_fail:]
    ) and first_fail > 0:
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[str | bytes]) -> list[dict]:
    """Classify tests across ordered runs; result is ranked deterministically."""
    parsed = [parse_junit(r) for r in runs]
    ids = sorted({i for run in parsed for i in run})
    rows: list[dict] = []
    for ident in ids:
        statuses: list[str] = []
        durations: list[float] = []
        skipped = 0
        for run in parsed:
            if ident not in run:
                continue
            status, duration = run[ident]
            if status == SKIPPED:
                skipped += 1
                continue
            statuses.append(status)
            if duration is not None:
                durations.append(duration)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        rows.append(
            {
                "test": ident,
                "classification": _classify(statuses),
                "runs": len(statuses),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "pass_rate": _rate(passed, len(statuses)),
                "transitions": transitions,
                "duration_p95": _p95(durations),
            }
        )
    rows.sort(key=lambda r: (-r["transitions"], -r["failed"], r["test"]))
    return rows


def render_json(rows: list[dict]) -> str:
    return json.dumps(rows, sort_keys=True, indent=2) + "\n"


def _cell(value: object) -> str:
    text = "-" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(rows: list[dict]) -> str:
    out = ["## Flaky test triage", ""]
    if not rows:
        out.append("_No tests found._")
        return "\n".join(out) + "\n"
    out.append(
        "| Test | Class | Runs | Passed | Failed | Skipped | Pass rate "
        "| Transitions | p95 (s) |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        cells = [
            r["test"], r["classification"], r["runs"], r["passed"], r["failed"],
            r["skipped"], r["pass_rate"], r["transitions"], r["duration_p95"],
        ]
        out.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(out) + "\n"
